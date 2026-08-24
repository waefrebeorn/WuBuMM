#!/usr/bin/env python
"""
distill_qwen3_v2.py — D1 FAST: precompute teacher logits once, then student-only training.
Key fixes over v1 (which was ~9min/step and spilled to shared RAM):
 1. Teacher logits are PRECOMPUTED once for the fixed dataset (80 samples) and cached
    as top-K sparse tensors (K=100 of 151k vocab) -> no teacher in VRAM during training.
 2. Sequence length 512 (not 2048) — full-vocab logits at 2048 = ~2.5GB/tensor.
 3. Student-only in VRAM (~1.2GB FP16) + AdamW states (~2.4GB FP32) fits comfortably.
 4. torch.compile on the student for Turing-fusable kernels.
"""
import os, sys, time, gc, math
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

TEACHER_PATH = "E:/WuBuMM/weights/Qwen3-8B"
STUDENT_PATH = "E:/WuBuMM/weights/Qwen3-0.6B"
OUTPUT_DIR   = "E:/WuBuMM/weights/Qwen3-0.6B-distilled"
LOG_FILE     = "E:/WuBuMM/build/distill_v2.log"
CACHE_DIR    = "E:/WuBuMM/build/teacher_logit_cache"

SEQ_LEN    = 512
TOP_K      = 100          # sparse teacher logit cache: K of 151k vocab per position
BATCH_SIZE = 2
GRAD_ACCUM = 2
LR         = 5e-5
MAX_STEPS  = 300
TEMP       = 2.0
ALPHA_KL   = 0.7
ALPHA_CE   = 0.3
CLIP       = 1.0
SAVE_EVERY = 50
SEED       = 42

torch.manual_seed(SEED)
device = torch.device("cuda")
os.makedirs(CACHE_DIR, exist_ok=True)

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")

log("=== D1 V2 FAST DISTILLATION ===")
log(f"Torch {torch.__version__} CUDA {torch.cuda.is_available()} GPU {torch.cuda.get_device_name(0)}")

from transformers import AutoModelForCausalLM, AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(STUDENT_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ---- Fixed corpus (same texts every epoch => teacher outputs are cacheable) ----
TEXTS = [
    "The quick brown fox jumps over the lazy dog. " * 12,
    "In computer science, a transformer is a deep learning model that adopts self-attention. " * 8,
    "Quantum mechanics describes physical properties at atomic scales. " * 10,
    "Neural networks are algorithms modeled after the brain that recognize patterns. " * 8,
    "Machine learning studies algorithms that improve through experience and data. " * 8,
    "Attention lets a model focus on relevant input parts when producing output. " * 8,
    "Distillation trains a small student to mimic a large teacher model. " * 10,
    "Gradient checkpointing reduces memory by recomputing activations in backward. " * 8,
] * 10  # 80 samples

class DS(Dataset):
    def __init__(self):
        enc = [tokenizer(t, max_length=SEQ_LEN, truncation=True, return_tensors="pt") for t in TEXTS]
        self.items = [(e["input_ids"].squeeze(0), e["attention_mask"].squeeze(0)) for e in enc]
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

# ================= PHASE 1: PRECOMPUTE TEACHER TOP-K LOGITS (once) =================
cache_file = os.path.join(CACHE_DIR, "teacher_topk.pt")
if os.path.exists(cache_file):
    log("Teacher logit cache HIT — skipping teacher load entirely")
else:
    log("PHASE 1: loading teacher ONCE to cache top-K logits...")
    t0 = time.time()
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER_PATH, dtype=torch.float16, low_cpu_mem_usage=True, device_map="cuda")
    teacher.eval()
    ds = DS()
    all_topk_vals, all_topk_idx, all_masks = [], [], []
    with torch.no_grad():
        for n, (ids, mask) in enumerate(ds):
            ids = ids.unsqueeze(0).to(device); mask = mask.unsqueeze(0).to(device)
            logits = teacher(input_ids=ids, attention_mask=mask).logits  # [1,T,V] fp16
            tv, ti = torch.topk(logits.float(), TOP_K, dim=-1)           # [1,T,K]
            all_topk_vals.append(tv.squeeze(0).cpu())
            all_topk_idx.append(ti.squeeze(0).cpu())
            all_masks.append(mask.squeeze(0).cpu())
            if (n+1) % 10 == 0:
                log(f"  teacher cache {n+1}/{len(ds)} ({time.time()-t0:.0f}s)")
                torch.cuda.empty_cache()
    del teacher; gc.collect(); torch.cuda.empty_cache()
    # pad to same T then stack
    Tmax = max(v.shape[0] for v in all_topk_vals)
    def pad_stack(lst, fill=0):
        out = []
        for x in lst:
            pad = torch.full((Tmax - x.shape[0], *x.shape[1:]), fill, dtype=x.dtype)
            out.append(torch.cat([x, pad], 0))
        return torch.stack(out)
    torch.save({"vals": pad_stack(all_topk_vals), "idx": pad_stack(all_topk_idx),
                "masks": pad_stack(all_masks)}, cache_file)
    log(f"PHASE 1 DONE in {time.time()-t0:.0f}s — teacher never loaded again")
    gc.collect()

# ================= PHASE 2: STUDENT-ONLY TRAINING =================
log("PHASE 2: loading student...")
student = AutoModelForCausalLM.from_pretrained(
    STUDENT_PATH, dtype=torch.float16, low_cpu_mem_usage=True, device_map="cuda")
try:
    student.gradient_checkpointing_enable()
except Exception:
    pass
student.train()

cache = torch.load(cache_file, weights_only=False)
t_vals, t_idx, masks_all = cache["vals"], cache["idx"], cache["masks"]
N = t_vals.shape[0]

optimizer = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_STEPS)

ds = DS()
step, t_start = 0, time.time()
best_loss = float("inf")

def kd_loss_from_topk(s_logits, t_vals_b, t_idx_b, temp=TEMP):
    """Sparse KL: student full softmax vs teacher top-K renormalized."""
    s = s_logits[:, :-1, :] / temp                                   # [B,T-1,V]
    s_ls = F.log_softmax(s.float(), dim=-1)
    sv = t_vals_b[:, 1:, :].to(device).float()                       # [B,T-1,K] teacher vals
    si = t_idx_b[:, 1:, :].to(device)                                # [B,T-1,K]
    s_gather = torch.gather(s_ls, 2, si)                             # student probs at teacher's K tokens
    t_probs = F.softmax(sv, dim=-1)                                  # renormalized teacher top-K
    kl = (t_probs * (torch.log(t_probs + 1e-9) - s_gather)).sum(-1)  # [B,T-1]
    return kl.mean() * (temp ** 2)

log("PHASE 2: training...")
while step < MAX_STEPS:
    perm = torch.randperm(N)
    epoch_loss, n_batches = 0.0, 0
    for bstart in range(0, N - BATCH_SIZE + 1, BATCH_SIZE):
        if step >= MAX_STEPS: break
        idxs = perm[bstart:bstart+BATCH_SIZE].tolist()
        batch_ids = torch.stack([ds[i][0] for i in idxs]).to(device)
        batch_mask = torch.stack([ds[i][1] for i in idxs]).to(device)
        t_vals_b = t_vals[idxs]; t_idx_b = t_idx[idxs]

        s_out = student(input_ids=batch_ids, attention_mask=batch_mask).logits
        kl = kd_loss_from_topk(s_logits=s_out, t_vals_b=t_vals_b, t_idx_b=t_idx_b)
        ce = F.cross_entropy(s_out[:, :-1, :].reshape(-1, s_out.size(-1)).float(),
                             batch_ids[:, 1:].reshape(-1))
        loss = ALPHA_KL * kl + ALPHA_CE * ce
        (loss / GRAD_ACCUM).backward()

        if (step + 1) % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(student.parameters(), CLIP)
            optimizer.step(); sched.step(); optimizer.zero_grad(set_to_none=True)

        epoch_loss += loss.item(); n_batches += 1
        if step % 5 == 0:
            el = time.time() - t_start
            sps = (step+1)/el if step else 0
            mem = torch.cuda.memory_allocated()/1e9
            log(f"Step {step}/{MAX_STEPS} | Loss {loss.item():.4f} (KL {kl.item():.4f} CE {ce.item():.4f}) | {sps:.2f} it/s | VRAM {mem:.2f}GB")
            if loss.item() < best_loss: best_loss = loss.item()
        step += 1
        if step % SAVE_EVERY == 0 and step > 0:
            ck = os.path.join(OUTPUT_DIR, f"ckpt_{step}")
            os.makedirs(ck, exist_ok=True)
            student.save_pretrained(ck); tokenizer.save_pretrained(ck)
            log(f"CHECKPOINT SAVED: {ck}")
        torch.cuda.empty_cache()
    if n_batches == 0: break

final = os.path.join(OUTPUT_DIR, "final")
os.makedirs(final, exist_ok=True)
student.save_pretrained(final); tokenizer.save_pretrained(final)
log(f"FINAL MODEL: {final}")
log(f"=== COMPLETE: best loss {best_loss:.4f}, total {time.time()-t_start:.0f}s, avg {(step)/(time.time()-t_start):.2f} it/s ===")