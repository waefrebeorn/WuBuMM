#!/usr/bin/env python
"""
cache_teacher_logprobs.py — Lightning-OPD Phase A: precompute teacher top-k
logits over the Music3 corpus ONCE. Output: .npz shards of {input_ids,
attention_mask, topk_ids[.,10], topk_logps[.,10], teacher_lse[.,1]} per row.
teacher_lse = teacher full-vocab logsumexp per position — the TA-OPD tail-correction
enabler (arXiv:2608.14728): q_tail = log(1 - sum_topk q) = lse - logsumexp(topk).
Training then runs student-only.
"""
import os, sys, json, time
os.environ.setdefault('HF_HOME', 'E:/WuBuMM/build/hf_cache')
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CORPUS = sys.argv[1] if len(sys.argv) > 1 else 'E:/WuBuMM/build/corpus/music3_gkd.jsonl'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'E:/WuBuMM/build/corpus/teacher_topk'
TEACHER = 'E:/WuBuMM/weights/Qwen3-8B'
K = 10
MAXLEN = 128          # captions are short; 256 wasted 2x compute per row
SHARD = 512
FWD_CHUNK = 8         # rows per teacher forward — DA-verified: bnb NF4 gemv
                      # collapses at B64 (20.1s) vs B8 (0.33s); small batch wins

os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained(TEACHER)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

qc = {'load_in_4bit': True, 'bnb_4bit_compute_dtype': 'float16',
      'bnb_4bit_quant_type': 'nf4'}
from transformers import BitsAndBytesConfig
teacher = AutoModelForCausalLM.from_pretrained(
    TEACHER, quantization_config=BitsAndBytesConfig(**qc),
    device_map='cuda', attn_implementation='sdpa').eval()
print('[cache] teacher 4-bit loaded', flush=True)

def row_text(r):
    m = r.get('messages')
    if isinstance(m, list):
        return '\n'.join(x.get('content', '') for x in m if x.get('role') == 'user')
    return r.get('text', '')

rows = [row_text(json.loads(l)) for l in open(CORPUS, encoding='utf-8')]
print(f'[cache] {len(rows)} rows', flush=True)

t0 = time.time()
shard, sidx = [], 0
def flush(shard, idx):
    if not shard:
        return
    ids = tok([s for s, _ in shard], return_tensors=None, add_special_tokens=True)
    np.savez_compressed(f'{OUT}/shard_{idx:05d}.npz',
        allow_pickle=False,
        **{f'r{i}': np.stack([
            np.asarray(ids['input_ids'][i])[:MAXLEN],
            _tk[i][:len(ids['input_ids'][i][:MAXLEN]), :K],
            _tl[i][:len(ids['input_ids'][i][:MAXLEN]), :K]])
        for i, (_, (_tk, _tl)) in enumerate(shard)})
    print(f'[cache] shard {idx} written ({time.time()-t0:.0f}s elapsed)', flush=True)

for start in range(0, len(rows), SHARD):
    batch_texts = rows[start:start+SHARD]
    enc = tok(batch_texts, return_tensors='pt', padding=True,
              truncation=True, max_length=MAXLEN).to('cuda')
    # chunked forward: full-vocab logits [B,T,V~152k] blow 8GB VRAM at B=512.
    # Process 16 rows at a time inside the batch; keep top-k only.
    tk_ids_l, tk_vals_l, lse_l = [], [], []
    with torch.no_grad():
        for cs in range(0, enc['input_ids'].shape[0], FWD_CHUNK):
            sub = {k: v[cs:cs+FWD_CHUNK] for k, v in enc.items()}
            logits = teacher(**sub).logits
            # memory-safe topk: never materialize full log_softmax in fp32.
            # topk on raw logits (monotonic) then gather+normalize only k values.
            tv_raw, ti = torch.topk(logits[:, :-1], K, dim=-1)
            lse = torch.logsumexp(logits[:, :-1], dim=-1)   # [B,T-1] full-vocab LSE
            tv = tv_raw - lse.unsqueeze(-1)            # true top-k log-probs
            tk_ids_l.append(ti.int().cpu())
            tk_vals_l.append(tv.half().cpu())
            lse_l.append(lse.float().cpu())            # TA-OPD tail term needs this
            del logits, tv_raw, lse, tv, ti
            torch.cuda.empty_cache()
    tk_ids = torch.cat(tk_ids_l).numpy()
    tk_vals = torch.cat(tk_vals_l).numpy()
    tch_lse = torch.cat(lse_l).numpy()
    ids_list = enc['input_ids'].cpu().numpy()
    attn = enc['attention_mask'].cpu().numpy()
    np.savez_compressed(f'{OUT}/shard_{start//SHARD:05d}.npz',
        input_ids=ids_list.astype(np.int32),
        attention_mask=attn.astype(np.int8),
        topk_ids=tk_ids.astype(np.int32),
        topk_logps=tk_vals,
        teacher_lse=tch_lse)
    done = start + len(batch_texts)
    rate = done / (time.time() - t0)
    eta = (len(rows) - done) / max(rate, 1e-9)
    print(f'[cache] {done}/{len(rows)} rows  ({rate:.1f} rows/s, ETA {eta/60:.0f} min)', flush=True)

print(f'[cache] DONE in {(time.time()-t0)/60:.1f} min -> {OUT}', flush=True)