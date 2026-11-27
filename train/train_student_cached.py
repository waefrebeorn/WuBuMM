#!/usr/bin/env python
"""
train_student_cached.py — Lightning-OPD Phase B: student-only training against
the cached teacher top-k log-probs. No teacher in VRAM. Loss = forward KL over
teacher top-k support (verl-style forward_kl_topk), restricted to real tokens.

Usage:
  train_student_cached.py [max_steps] [lr]
"""
import os, sys, json, glob, time
os.environ.setdefault('HF_HOME', 'E:/WuBuMM/build/hf_cache')
os.environ['TRL_EXPERIMENTAL_SILENCE'] = '1'
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

CACHE_DIR = 'E:/WuBuMM/build/corpus/teacher_topk_c1'
STUDENT = 'E:/WuBuMM/weights/Qwen3-0.6B'
OUT = 'E:/WuBuMM/weights/Qwen3-0.6B-gkd-c2'

MAX_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
LR = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-4
BATCH = 8
GRAD_ACCUM = 4
K = 10


class CachedKD(Dataset):
    """Lazy shard reader — loads npz windows on demand, never holds all shards."""
    def __init__(self):
        self.files = sorted(glob.glob(f'{CACHE_DIR}/shard_*.npz'))
        self.index = []          # (file_idx, row_in_shard)
        for fi, f in enumerate(self.files):
            with np.load(f) as z:
                n = z['input_ids'].shape[0]
            self.index.extend([(fi, i) for i in range(n)])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        fi, ri = self.index[i]
        with np.load(self.files[fi]) as z:
            ids = z['input_ids'][ri]
            am = z['attention_mask'][ri]
            tk = z['topk_ids'][ri]
            tl = z['topk_logps'][ri]
        lse = z['teacher_lse'][ri] if 'teacher_lse' in z.files else None
        L = min(int(am.sum()), len(ids) - 1)
        out3 = (torch.from_numpy(ids[:L + 1].astype(np.int64)),
                torch.from_numpy(tk[:L].astype(np.int64)),
                torch.from_numpy(tl[:L].astype(np.float32)))
        if lse is None:
            return out3 + (None,)
        return out3 + (torch.from_numpy(lse[:L].astype(np.float32)),)


def collate(batch):
    has_lse = batch[0][-1] is not None
    L = max(x[0].shape[0] for x in batch)
    P = max(x[1].shape[0] for x in batch)
    ids = torch.full((len(batch), L), 151643, dtype=torch.long)
    tk = torch.zeros((len(batch), P, K), dtype=torch.long)
    tl = torch.full((len(batch), P, K), -1e9, dtype=torch.float32)
    mask = torch.zeros((len(batch), P), dtype=torch.bool)
    lse = torch.zeros((len(batch), P)) if has_lse else None
    for b, row in enumerate(batch):
        a, t, l = row[0], row[1], row[2]
        ids[b, :a.shape[0]] = a
        tk[b, :t.shape[0]] = t
        tl[b, :l.shape[0]] = l
        mask[b, :t.shape[0]] = True
        if has_lse:
            lse[b, :row[3].shape[0]] = row[3]
    return (ids, tk, tl, mask, lse) if has_lse else (ids, tk, tl, mask, None)


def kd_loss(student_logits, tk_ids, tk_logps, mask, teacher_lse=None):
    # student log-probs at teacher's top-k ids: gather from full softmax
    logp = torch.log_softmax(student_logits[:, :-1], dim=-1)  # [B,L-1,V]
    B, Lm1, _ = logp.shape
    g = logp.gather(-1, tk_ids[:, :Lm1])  # [B,L-1,K]
    # forward KL over top-k support: sum_k p_t(k) * (log p_t(k) - log p_s(k))
    pt = tk_logps[:, :Lm1].exp()
    # SKD: skew target = α * pT + (1 - α) * pS (α≈0.1)
    alpha = 0.1
    # Use student logp (g) for pS over the top-k ids: log pS(k) = logsumexp over tokens? Actually g = log pS(k)
    # Use pt = pT(k)
    # Reframe target log probs: pt_skew = alpha * pt + (1 - alpha) * pS (where pS = exp(g)?? Actually g = log pS(k) — need pS(k) = exp(g))
    # Instead: compute target_logp_t_skew = torch.log(pt + 1e-8)
    # target_logp_s = g (already log pS)
    # Skewed target: target_logp = alpha * target_logp_t_skew + (1 - alpha) * g
    # forward KL: sum_k target_weight_k * (target_logp_k - logp(k)) — but logp(k) = g (same as pS)
    # Final: sum_k (alpha * pt + (1-alpha)*pS) * (alpha * log(pt) + (1-alpha)*g - g)
    # Simplify: alpha * (pt * (log(pt) - g)) + (1-alpha) * (pS * (g - g)) = alpha * (pt * (log(pt) - g))
    # That collapses: only teacher contribution remains? Wait, SKD was for stability when pS ≈0.
    # For offline cached-logprob: pS is stable, so alpha can be small; pure FKL is still fine. Keep small alpha for safety.
    # Use alpha scaled with KL magnitude for stability:
    kl_fkl = (pt * (tk_logps[:, :Lm1] - g)).sum(-1)  # [B,L-1]
    # SRKL complementary term (DistiLLM): negative entropy of pS over top-k, summed over K
    srkl = -(torch.exp(g) * g).sum(-1)  # [B,L-1]
    kl = kl_fkl + 0.3 * srkl
    # TA-OPD tail correction (arXiv:2608.14728): virtual tail token bounds full-vocab KL.
    if teacher_lse is not None:
        lse_t = teacher_lse[:, :Lm1]                       # [B,L-1] teacher full LSE
        topk_sum_t = tk_logps[:, :Lm1].exp().sum(-1).clamp(max=1.0 - 1e-6)
        q_tail = ((lse_t - topk_sum_t.clamp(min=1e-8).log()).exp()).clamp(min=1e-8)
        p_tail = (1.0 - topk_sum_t).clamp(min=1e-8)        # teacher tail mass target
        s_topk = g.exp().sum(-1).clamp(max=1.0 - 1e-6)     # student top-k mass
        logp_all = torch.logsumexp(student_logits[:, :-1], dim=-1)   # student full LSE
        s_lse = logp_all                                    # log Z_s
        # student tail prob: 1 - sum_topk pS; via full softmax: exp(lse_s) relation:
        # pS_tail = 1 - sum_topk pS(k); compute directly from gathered logps.
        s_tail = (1.0 - s_topk).clamp(min=1e-8)
        kl_tail = p_tail * (p_tail.log() - s_tail.log())
        kl = kl + kl_tail
    m = mask[:, :Lm1]
    return (kl * m).sum() / m.sum().clamp(min=1)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    tok = AutoTokenizer.from_pretrained(STUDENT)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = CachedKD()
    print(f'[train] {len(ds)} cached rows', flush=True)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, collate_fn=collate,
                    num_workers=0, drop_last=True)

    model = AutoModelForCausalLM.from_pretrained(
        STUDENT, dtype=torch.float16, attn_implementation='sdpa').cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(
        r=64, lora_alpha=16, lora_dropout=0.05,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                        'gate_proj', 'up_proj', 'down_proj'],
        task_type='CAUSAL_LM'))
    model.train()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=LR, weight_decay=0.01)
    total = MAX_STEPS * GRAD_ACCUM
    sched = get_cosine_schedule_with_warmup(opt, int(0.03 * total), total)

    t0 = time.time()
    step = 0
    accum = 0
    running = 0.0
    done = False
    for epoch in range(100):
        if done:
            break
        for ids, tk, tl, mask, lse in dl:
            ids, tk, tl, mask = ids.cuda(), tk.cuda(), tl.cuda(), mask.cuda()
            if lse is not None:
                lse = lse.cuda()
            out = model(input_ids=ids).logits.float()
            loss = kd_loss(out, tk, tl, mask, lse) / GRAD_ACCUM
            loss.backward()
            running += loss.item()
            accum += 1
            del out
            if accum == GRAD_ACCUM:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                accum = 0
                step += 1
                if step % 10 == 0:
                    sps = step / (time.time() - t0)
                    print(f'[train] step {step}/{MAX_STEPS} '
                          f'loss={running / (10 * GRAD_ACCUM):.4f} '
                          f'({sps:.2f} steps/s, ETA {(MAX_STEPS - step) / max(sps,1e-9)/60:.0f} min)',
                          flush=True)
                    running = 0.0
                if step % 250 == 0 or step == MAX_STEPS:
                    ck = f'{OUT}/ckpt_{step}'
                    os.makedirs(ck, exist_ok=True)
                    model.save_pretrained(ck)
                    print(f'[train] saved {ck}', flush=True)
                if step >= MAX_STEPS:
                    done = True
                    break
    print(f'[done] {step} steps in {(time.time()-t0)/60:.1f} min -> {OUT}', flush=True)


if __name__ == '__main__':
    main()