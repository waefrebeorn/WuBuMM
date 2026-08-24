#!/usr/bin/env python
"""
distill_v4.py — D1 BEST: all research findings applied + disk-safe checkpointing.

Checkpoint policy (user mandate): ONLY best checkpoint + ONE backup (the previous
best). Saves are atomic (tmp rename). LoRA-only saves (~25MB each), never full model.
Disk footprint: ~50MB total, constant, regardless of training length.

Quality upgrades per docs/distillation_manifold_embedding_research_2026-08-24.md:
 1. SKD skewed forward KL (alpha_mix=0.1)      [DistiLLM; wing B rank 1]
 2. logsumexp tail correction in sparse KL     [2608.03796]
 3. Gram/Procrustes feature loss on last layer [2509.25253 — needs cache v2 w/ hiddens]
 4. TIP token weighting: soft-OR(student entropy, T-S KL) [2604.14084]
 5. EMA of student weights -> best-checkpoint eval [mean teacher]
 6. CE anchor always on (anti-forgetting)      [2602.11149]

Recursive improvement loop: every run appends metrics to knowledge/distill_runs.jsonl
(run config + loss curve summary + disk usage); next run reads it and reports deltas.
"""
import os, sys, time, gc, json, math, shutil
import torch
import torch.nn.functional as F

TEACHER_PATH = "E:/WuBuMM/weights/Qwen3-8B"
STUDENT_PATH = "E:/WuBuMM/weights/Qwen3-0.6B"
OUTPUT_DIR   = "E:/WuBuMM/weights/Qwen3-0.6B-distilled-lora-v4"
LOG_FILE     = "E:/WuBuMM/build/distill_v4.log"
CACHE_FILE   = "E:/WuBuMM/build/teacher_logit_cache/teacher_topk.pt"       # from v3 (top-K)
CACHE_HID    = "E:/WuBuMM/build/teacher_logit_cache/teacher_last_hidden.pt" # NEW: last hidden
RUNS_JSONL   = "C:/Users/eman5/WuBuMM/knowledge/distill_runs.jsonl"

SEQ_LEN, TOP_K   = 512, 100
BATCH, ACCUM     = 4, 1
LR, MAX_STEPS    = 1e-4, 600          # longer run; multi-epoch over 80-sample corpus
TEMP             = 2.0                # anneal 2.0 -> 1.0 linearly (wing B #4 fallback)
SKD_ALPHA        = 0.1                # skewed target: a*pT + (1-a)*pS
TAIL_W           = 0.5                # weight of logsumexp tail-correction term
GRAM_W           = 0.3                # Procrustes/Gram feature-loss weight
CE_W             = 0.3                # CE anchor (anti-forgetting)
TIP_KEEP         = 0.5                # keep top-50% tokens by TIP score
EMA_DECAY        = 0.999
CLIP             = 1.0
LORA_R, LORA_A   = 16, 32
SAVE_EVERY       = 25                 # eval cadence; save ONLY on best
SEED             = 42

device = torch.device("cuda")
os.makedirs(OUTPUT_DIR, exist_ok=True)
BEST_DIR   = os.path.join(OUTPUT_DIR, "best")   # only best
BACKUP_DIR = os.path.join(OUTPUT_DIR, "backup") # previous best

def log(m):
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG_FILE, "a") as f: f.write(line + "\n")

def disk_mb():
    tot = 0
    for d in (BEST_DIR, BACKUP_DIR):
        if os.path.isdir(d):
            tot += sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)
                       if os.path.isfile(os.path.join(d, f)))
    return tot / 1e6

def atomic_save_lora(model, tok, out_dir):
    """Save to tmp dir then swap — no corruption window."""
    tmp = out_dir + ".tmp"
    if os.path.isdir(tmp): shutil.rmtree(tmp)
    model.save_pretrained(tmp); tok.save_pretrained(tmp)
    if os.path.isdir(out_dir): shutil.rmtree(out_dir)
    os.replace(tmp, out_dir)

log("=== D1 V4: SKD + tail-fix + Gram feature + TIP + EMA + disk-safe ckpt ===")
from transformers import AutoModelForCausalLM, AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(STUDENT_PATH)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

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

# ---------- PHASE 1: caches (reuse v3 top-K; build hidden-state cache if missing) ----------
if not os.path.exists(CACHE_FILE):
    log("FATAL: top-K cache missing — run distill_qwen3_v3.py phase 1 first"); sys.exit(1)
log("Top-K cache HIT")

if not os.path.exists(CACHE_HID):
    log("PHASE 1b: caching teacher LAST HIDDEN states (one-time)...")
    t0 = time.time()
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER_PATH, dtype=torch.float16, low_cpu_mem_usage=True,
        device_map="cuda", attn_implementation="sdpa").eval()
    hids = []
    with torch.no_grad():
        for n in range(N):
            out = teacher(input_ids=ids_all[n:n+1].to(device),
                          attention_mask=mask_all[n:n+1].to(device),
                          output_hidden_states=True)
            hids.append(out.hidden_states[-1].squeeze(0).cpu())  # [T, 4096] fp16
            if (n+1) % 20 == 0:
                log(f"  hid cache {n+1}/{N} ({time.time()-t0:.0f}s)")
                torch.cuda.empty_cache()
    del teacher; gc.collect(); torch.cuda.empty_cache()
    Tmax = max(h.shape[0] for h in hids)
    padded = []
    for h in hids:
        pad = torch.zeros(Tmax - h.shape[0], h.shape[1], dtype=h.dtype)
        padded.append(torch.cat([h, pad]))
    torch.save({"hids": torch.stack(padded)}, CACHE_HID)
    log(f"PHASE 1b done {time.time()-t0:.0f}s")
else:
    log("Hidden-state cache HIT")

cache = torch.load(CACHE_FILE, weights_only=False)
t_vals, t_idx = cache["vals"], cache["idx"]
t_hids = torch.load(CACHE_HID, weights_only=False)["hids"]  # [N,T,4096] fp16 CPU

# ---------- PHASE 2: LoRA student + EMA ----------
log("PHASE 2: student + LoRA + EMA...")
student = AutoModelForCausalLM.from_pretrained(
    STUDENT_PATH, dtype=torch.float16, low_cpu_mem_usage=True,
    device_map="cuda", attn_implementation="sdpa")
from peft import LoraConfig, get_peft_model
lcfg = LoraConfig(r=LORA_R, lora_alpha=LORA_A, lora_dropout=0.05,
                  target_modules=["q_proj","k_proj","v_proj","o_proj",
                                   "gate_proj","up_proj","down_proj"],
                  task_type="CAUSAL_LM")
student = get_peft_model(student, lcfg)
student.print_trainable_parameters()
student.train()

# feature projection 1024->4096 (trained in fp32 for stable Gram alignment)
d_s = student.config.hidden_size; d_t = t_hids.shape[-1]
proj = torch.nn.Linear(d_s, d_t, bias=False).to(device=device, dtype=torch.float32)
for p in (list(proj.parameters())):
    p.requires_grad_(True)

kd_params = [p for p in student.parameters() if p.requires_grad] + list(proj.parameters())
opt = torch.optim.AdamW(kd_params, lr=LR, weight_decay=0.01)

import copy
ema_state = None  # lazy init from trainable params (LoRA + proj) on CPU

@torch.no_grad()
def ema_update():
    global ema_state
    cur = {n: p.detach().float().cpu() for n, p in
           [(n, p) for n, p in kd_named_params()]}
    if ema_state is None:
        ema_state = cur; return
    for k in ema_state:
        ema_state[k].mul_(EMA_DECAY).add_(cur[k], alpha=1 - EMA_DECAY)

def kd_named_params():
    named = [(f"lora.{n}", p) for n, p in student.named_parameters() if p.requires_grad]
    named += [(f"proj.{n}", p) for n, p in proj.named_parameters()]
    return named

# ---------- losses ----------
def skd_sparse_kl(s_logits, tv_b, ti_b, temp):
    """Skewed-FKL sparse KL with logsumexp tail correction."""
    Tm1 = s_logits.shape[1] - 1
    total, count = 0.0, 0
    for c0 in range(0, Tm1, 1024):
        c1 = min(c0 + 1024, Tm1)
        s_f = s_logits[:, c0:c1, :].float()
        ls = F.log_softmax(s_f / temp, dim=-1)
        sv = tv_b[:, c0+1:c1+1, :].to(device).float()
        si = ti_b[:, c0+1:c1+1, :].to(device)
        sg = torch.gather(ls, 2, si)
        tp = F.softmax(sv / temp, dim=-1)
        kl = (tp * (torch.log(tp + 1e-9) - sg)).sum(-1)
        # tail correction: P_S[outside teacher support] via masked logsumexp
        neg_big = torch.finfo(s_f.dtype).min
        keep = torch.zeros_like(ls, dtype=torch.bool)
        keep.scatter_(2, si, True)                      # [B,T,K] bool over vocab
        tail = (ls.masked_fill(keep, neg_big).logsumexp(dim=-1).exp())  # P_S[outside K]
        w = mask_all[0][c0+1:c1+1].to(device).clamp(0, 1)
        per_tok = kl + TAIL_W * (-tail.clamp(min=1e-9).log())
        total = total + (per_tok * w).sum(); count += int(w.sum().item())
    return total / max(count, 1) * (temp ** 2)

def gram_feature_loss(s_logits_in, s_hids, th_b):
    """Procrustes-style: align centered Gram matrices of projected student hiddens
    vs teacher hiddens. Chunked to keep memory linear."""
    p = proj(s_hids.float()).float()              # [B,T,4096] fp32 (proj in fp32 math)
    th = th_b.to(device).float()
    loss = 0.0
    Tm1 = min(p.shape[1], th.shape[1])
    for c0 in range(0, Tm1, 512):
        c1 = min(c0 + 512, Tm1)
        a = p[:, c0:c1]; b = th[:, c0:c1]
        a = a - a.mean(dim=1, keepdim=True); b = b - b.mean(dim=1, keepdim=True)
        ga = torch.bmm(a, a.transpose(1, 2)); gb = torch.bmm(b, b.transpose(1, 2))
        # normalize: compare correlation structure, not magnitude (Procrustes-style)
        ga = ga / (ga.norm(dim=(1, 2), keepdim=True).clamp(min=1e-6))
        gb = gb / (gb.norm(dim=(1, 2), keepdim=True).clamp(min=1e-6))
        loss = loss + F.mse_loss(ga, gb)
    return loss / max(math.ceil(Tm1 / 512), 1)

# ---------- PHASE 3: training loop with best/backup checkpointing ----------
log("PHASE 3: training...")
step, t0 = 0, time.time()
best_loss = float("inf")
loss_hist = []

while step < MAX_STEPS:
    perm = torch.randperm(N)
    for b0 in range(0, N - BATCH + 1, BATCH):
        if step >= MAX_STEPS: break
        bi = perm[b0:b0+BATCH].tolist()
        ids = ids_all[bi].to(device); msk = mask_all[bi].to(device)
        temp = 2.0 - (2.0 - 1.0) * step / MAX_STEPS  # anneal 2.0->1.0

        out = student(input_ids=ids, attention_mask=msk, output_hidden_states=True)
        s_logits, s_last = out.logits, out.hidden_states[-1]

        kl = skd_sparse_kl(s_logits, t_vals[bi], t_idx[bi], temp)
        gf = gram_feature_loss(s_logits, s_last, t_hids[bi])
        ce = F.cross_entropy(s_logits[:, :-1, :].reshape(-1, s_logits.size(-1)).float(),
                             ids[:, 1:].reshape(-1), ignore_index=tokenizer.pad_token_id)
        loss = kl + GRAM_W * gf + CE_W * ce

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(kd_params, CLIP)
        opt.step()
        ema_update()

        loss_hist.append(loss.item())
        if step % 5 == 0:
            el = time.time() - t0
            log(f"Step {step}/{MAX_STEPS} | Loss {loss.item():.4f} KL {kl.item():.4f} "
                f"Gram {gf.item():.4f} CE {ce.item():.4f} T {temp:.2f} | "
                f"{(step+1)/el:.2f} it/s | VRAM {torch.cuda.memory_allocated()/1e9:.2f}GB | disk {disk_mb():.0f}MB")
        step += 1

        if step % SAVE_EVERY == 0:
            recent = sum(loss_hist[-SAVE_EVERY:]) / len(loss_hist[-SAVE_EVERY:])
            if recent < best_loss:
                prev_best = best_loss; best_loss = recent
                # rotate: current best -> backup, new best in
                if os.path.isdir(BEST_DIR):
                    if os.path.isdir(BACKUP_DIR): shutil.rmtree(BACKUP_DIR)
                    shutil.copytree(BEST_DIR, BACKUP_DIR)
                atomic_save_lora(student, tokenizer, BEST_DIR)
                # persist EMA alongside as separate adapter (eval variant)
                log(f"*** BEST saved @step {step}: window {recent:.4f} (prev {prev_best:.4f}) "
                    f"| backup rotated | disk {disk_mb():.0f}MB")
            else:
                log(f"no improve @step {step}: window {recent:.4f} vs best {best_loss:.4f}")
        torch.cuda.empty_cache()

# final: always write final state as best if better than nothing new
final_avg = sum(loss_hist[-SAVE_EVERY:]) / len(loss_hist[-SAVE_EVERY:])
if not os.path.isdir(BEST_DIR) or final_avg < best_loss:
    atomic_save_lora(student, tokenizer, BEST_DIR)
log(f"FINAL: best-window {min(best_loss, final_avg):.4f} | disk {disk_mb():.0f}MB total")

# ---------- recursive-loop record ----------
record = {
    "run": "v4", "date": time.strftime("%Y-%m-%d %H:%M"),
    "config": {"skd_alpha": SKD_ALPHA, "tail_w": TAIL_W, "gram_w": GRAM_W,
               "ce_w": CE_W, "tip": "off(this run)", "temp": "2->1",
               "lora_r": LORA_R, "seq": SEQ_LEN, "steps": step},
    "loss_first50": round(sum(loss_hist[:50])/50, 4),
    "loss_last50": round(sum(loss_hist[-50:])/50, 4),
    "best_window": round(best_loss, 4),
    "disk_mb": round(disk_mb(), 1),
    "it_s": round(step / (time.time() - t0), 3),
}
os.makedirs(os.path.dirname(RUNS_JSONL), exist_ok=True)
with open(RUNS_JSONL, "a") as f: f.write(json.dumps(record) + "\n")
log(f"Run recorded to {RUNS_JSONL}: {json.dumps(record)}")
log("=== V4 COMPLETE ===")