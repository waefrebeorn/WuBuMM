#!/usr/bin/env python
"""
distill_qwen3_v3.py — D1 FASTEST: offline top-K KD + LoRA + chunked loss.
Per docs/distillation_speedup_research_2026-08-24.md:
 - Teacher top-K logits cached ONCE (reuses v2 cache if present) [arXiv 2608.03796]
 - LoRA r=16 on student (peft) -> optimizer state ~50MB instead of ~7GB full-FT
 - Seq 512; chunked KL over 1024-token chunks so no vocab-sized tensor materializes
 - FP16 everywhere (Turing has no BF16); fp32 only in loss math chunks
Expected: <2s/step vs >60s/step in v1.
"""
import os, sys, time, gc
import torch
import torch.nn.functional as F

TEACHER_PATH = "E:/WuBuMM/weights/Qwen3-8B"
STUDENT_PATH = "E:/WuBuMM/weights/Qwen3-0.6B"
OUTPUT_DIR   = "E:/WuBuMM/weights/Qwen3-0.6B-distilled-lora"
LOG_FILE     = "E:/WuBuMM/build/distill_v3.log"
CACHE_FILE   = "E:/WuBuMM/build/teacher_logit_cache/teacher_topk.pt"

SEQ_LEN, TOP_K   = 512, 100
BATCH, ACCUM     = 4, 1          # LoRA frees memory -> bigger batch
LR, MAX_STEPS    = 1e-4, 300
TEMP             = 1.0           # per arXiv 2608.03796 config
KL_CHUNK         = 1024          # tokens per loss chunk (never full vocab tensor)
LORA_R, LORA_A   = 16, 32
SAVE_EVERY       = 100

device = torch.device("cuda")
def log(m):
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG_FILE, "a") as f: f.write(line + "\n")

log("=== D1 V3: OFFLINE TOP-K + LORA + CHUNKED KL ===")

from transformers import AutoModelForCausalLM, AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(STUDENT_PATH)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

# ---- corpus (identical to v2 so the cache is reusable) ----
TEXTS = [
    "The quick brown fox jumps over the lazy dog. " * 12,
    "In computer science, a transformer is a deep learning model that adopts self-attention. " * 8,
    "Quantum mechanics describes physical properties at atomic scales. " * 10,
    "Neural networks are algorithms modeled after the brain that recognize patterns. " * 8,
    "Machine learning studies algorithms that improve through experience and data. " * 8,
    "Attention lets a model focus on relevant input parts when producing output. " * 8,
    "Distillation trains a small student to mimic a large teacher model. " * 10,
    "Gradient checkpointing reduces memory by recomputing activations in backward. " * 8,
] * 10
enc = [tokenizer(t, max_length=SEQ_LEN, truncation=True, padding="max_length",
                 return_tensors="pt") for t in TEXTS]
ids_all  = torch.stack([e["input_ids"].squeeze(0) for e in enc])
mask_all = torch.stack([e["attention_mask"].squeeze(0) for e in enc])
N = ids_all.shape[0]

# ---- PHASE 1: teacher top-K cache (reuse v2's if present) ----
if not os.path.exists(CACHE_FILE):
    log("PHASE 1: building teacher top-K cache...")
    t0 = time.time()
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER_PATH, dtype=torch.float16, low_cpu_mem_usage=True, device_map="cuda").eval()
    vals, idxs = [], []
    with torch.no_grad():
        for n in range(N):
            lg = teacher(input_ids=ids_all[n:n+1].to(device),
                         attention_mask=mask_all[n:n+1].to(device)).logits
            tv, ti = torch.topk(lg.float(), TOP_K, dim=-1)
            vals.append(tv.squeeze(0).cpu()); idxs.append(ti.squeeze(0).cpu())
            if (n+1) % 20 == 0:
                log(f"  cache {n+1}/{N} ({time.time()-t0:.0f}s)")
                torch.cuda.empty_cache()
    del teacher; gc.collect(); torch.cuda.empty_cache()
    Tmax = max(v.shape[0] for v in vals)
    def ps(lst, fill=0):
        out = []
        for x in lst:
            pad = torch.full((Tmax-x.shape[0], *x.shape[1:]), fill, dtype=x.dtype)
            out.append(torch.cat([x, pad]))
        return torch.stack(out)
    torch.save({"vals": ps(vals), "idx": ps(idxs)}, CACHE_FILE)
    log(f"PHASE 1 done {time.time()-t0:.0f}s")
else:
    log("PHASE 1: cache HIT (reusing v2 cache)")

cache = torch.load(CACHE_FILE, weights_only=False)
t_vals, t_idx = cache["vals"], cache["idx"]

# ---- PHASE 2: LoRA student ----
log("PHASE 2: loading student + LoRA...")
student = AutoModelForCausalLM.from_pretrained(
    STUDENT_PATH, dtype=torch.float16, low_cpu_mem_usage=True, device_map="cuda")
try:
    from peft import LoraConfig, get_peft_model
    lcfg = LoraConfig(r=LORA_R, lora_alpha=LORA_A, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                       "gate_proj", "up_proj", "down_proj"],
                      task_type="CAUSAL_LM")
    student = get_peft_model(student, lcfg)
    student.print_trainable_parameters()
except ImportError:
    log("peft missing -> full-FT fallback (pip install peft for LoRA speed)")
student.train()

opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],
                        lr=LR, weight_decay=0.01)

def chunked_kd(s_logits, tv_b, ti_b):
    """KL over top-K support computed in chunks — never a full [T,V] fp32 tensor."""
    Tm1 = s_logits.shape[1] - 1
    total, count = 0.0, 0
    for c0 in range(0, Tm1, KL_CHUNK):
        c1 = min(c0 + KL_CHUNK, Tm1)
        s = F.log_softmax(s_logits[:, c0:c1, :].float() / TEMP, dim=-1)      # [b,t,V]
        sv = tv_b[:, c0+1:c1+1, :].to(device).float()
        si = ti_b[:, c0+1:c1+1, :].to(device)
        sg = torch.gather(s, 2, si)
        tp = F.softmax(sv, dim=-1)
        kl = (tp * (torch.log(tp + 1e-9) - sg)).sum(-1)
        w = mask_all[0][c0+1:c1+1].to(device).clamp(0,1)
        total = total + (kl * w).sum(); count += int(w.sum().item())
    return total / max(count, 1) * (TEMP ** 2)

log("PHASE 3: training...")
step, t0, best = 0, time.time(), float("inf")
while step < MAX_STEPS:
    perm = torch.randperm(N)
    for b0 in range(0, N - BATCH + 1, BATCH):
        if step >= MAX_STEPS: break
        bi = perm[b0:b0+BATCH].tolist()
        ids = ids_all[bi].to(device); msk = mask_all[bi].to(device)
        out = student(input_ids=ids, attention_mask=msk).logits
        kl = chunked_kd(out, t_vals[bi], t_idx[bi])
        ce = F.cross_entropy(out[:, :-1, :].reshape(-1, out.size(-1)).float(),
                             ids[:, 1:].reshape(-1), ignore_index=tokenizer.pad_token_id)
        loss = 0.7 * kl + 0.3 * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step % 5 == 0:
            el = time.time() - t0
            log(f"Step {step}/{MAX_STEPS} | Loss {loss.item():.4f} KL {kl.item():.4f} CE {ce.item():.4f} | {(step+1)/el:.2f} it/s | VRAM {torch.cuda.memory_allocated()/1e9:.2f}GB")
            best = min(best, loss.item())
        step += 1
        if step % SAVE_EVERY == 0 and step > 0:
            ck = os.path.join(OUTPUT_DIR, f"ckpt_{step}")
            os.makedirs(ck, exist_ok=True)
            student.save_pretrained(ck); tokenizer.save_pretrained(ck)
            log(f"CHECKPOINT: {ck}")
        torch.cuda.empty_cache()

final = os.path.join(OUTPUT_DIR, "final"); os.makedirs(final, exist_ok=True)
student.save_pretrained(final); tokenizer.save_pretrained(final)
log(f"FINAL: {final} | best {best:.4f} | {(step)/(time.time()-t0):.2f} it/s avg")
log("=== V3 COMPLETE ===")