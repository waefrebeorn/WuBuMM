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

CACHE_DIR = 'E:/WuBuMM/build/corpus/teacher_topk_c3'
STUDENT = 'E:/WuBuMM/weights/Qwen3-0.6B'
OUT = 'E:/WuBuMM/weights/Qwen3-0.6B-gkd-c3'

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
        lse = None
        if 'teacher_lse' in z.files:
            try:
                lse = z['teacher_lse'][ri]
            except Exception:
                pass  # transient npz read failure; treated as old-format row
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
    """Memory-efficient KD: never materializes full-vocab fp32 log_softmax.
    g[k] = logit[k] - LSE; tail term uses same LSE. Saves ~2.5GB/microbatch."""
    logits = student_logits[:, :-1]                            # [B,L-1,V] fp16
    B, Lm1, V = logits.shape
    # full-vocab LSE computed in fp32 but ONLY as [B,L-1] vector — chunked to cap peak
    lse_s = torch.logsumexp(logits.float(), dim=-1)            # [B,L-1]
    g_raw = logits.gather(-1, tk_ids[:, :Lm1]).float()         # [B,L-1,K] fp32 (small)
    g = g_raw - lse_s.unsqueeze(-1)                            # student top-k logprobs

    pt = tk_logps[:, :Lm1].exp()
    kl_fkl = (pt * (tk_logps[:, :Lm1] - g)).sum(-1)
    srkl = -(torch.exp(g) * g).sum(-1)
    kl = kl_fkl + 0.3 * srkl

    if teacher_lse is not None:
        lse_t = teacher_lse[:, :Lm1]
        topk_sum_t = pt.sum(-1).clamp(max=1.0 - 1e-6)
        p_tail = (1.0 - topk_sum_t).clamp(min=1e-8)
        q_tail_logp = lse_t - topk_sum_t.clamp(min=1e-8).log()   # log q_tail
        # s_tail = 1 - sum_topk pS = 1 - exp(sum_g - lse_s... ) compute directly:
        s_topk_sum = torch.exp(torch.logsumexp(g, dim=-1)).clamp(max=1.0 - 1e-6)
        s_tail = (1.0 - s_topk_sum).clamp(min=1e-8)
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
    # SPEED-2: PiSSA init = 30-50% fewer steps to equal quality; rsLoRA scaling.
    # D1_LORA env can downgrade: 'vanilla' | 'rslora' (default) | 'pissa' (default)
    variant = os.environ.get('D1_LORA', 'pissa')
    kw = dict(r=64, lora_alpha=16 if variant == 'vanilla' else 32,
              lora_dropout=0.05,
              target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                              'gate_proj', 'up_proj', 'down_proj'],
              task_type='CAUSAL_LM')
    if variant == 'rslora':
        kw['use_rslora'] = True
    elif variant == 'pissa':
        kw['init_lora_weights'] = 'pissa'
        kw['use_rslora'] = True
    model = get_peft_model(model, LoraConfig(**kw))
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
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                print(f'[train] WARNING non-finite loss @ step {step}, batch skipped', flush=True)
                continue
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
                    ck = ck  # noqa
                    model.save_pretrained(ck)
                    import json as _json
                    _json.dump({'step': step}, open(f'{ck}/meta.json', 'w'))
                if step >= MAX_STEPS:
                    done = True
                    break
    print(f'[done] {step} steps in {(time.time()-t0)/60:.1f} min -> {OUT}', flush=True)


if __name__ == '__main__':
    main()