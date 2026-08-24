#!/usr/bin/env python
"""
refresh_cache_from_student.py — Lightning-OPD Phase C: generate rollouts from
the CURRENT student LoRA, then score them with the teacher -> new cache shards.
Each loop cycle trains on supervision of its own distribution.

Usage: refresh_cache_from_student.py <lora_ckpt> <out_dir> [n_rows]
"""
import os, sys, json
os.environ.setdefault('HF_HOME', 'E:/WuBuMM/build/hf_cache')
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CKPT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else 'E:/WuBuMM/build/corpus/teacher_topk_c1'
N_ROWS = int(sys.argv[3]) if len(sys.argv) > 3 else 8000
STUDENT = 'E:/WuBuMM/weights/Qwen3-0.6B'
TEACHER = 'E:/WuBuMM/weights/Qwen3-8B'
CORPUS = 'E:/WuBuMM/build/corpus/music3_gkd.jsonl'
K = 10
MAXNEW = 96
SHARD = 512
FWD_CHUNK = 8

def row_text(r):
    m = r.get('messages')
    if isinstance(m, list):
        return '\n'.join(x.get('content', '') for x in m if x.get('role') == 'user')
    return r.get('text', '')

prompts = []
with open(CORPUS, encoding='utf-8') as f:
    for i, l in enumerate(f):
        if i >= N_ROWS:
            break
        prompts.append(row_text(json.loads(l)))
print(f'[refresh] {len(prompts)} seed prompts', flush=True)

tok = AutoTokenizer.from_pretrained(STUDENT)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# --- student generates continuations (on-policy states) ---
student = AutoModelForCausalLM.from_pretrained(
    STUDENT, dtype=torch.float16, attn_implementation='sdpa').cuda()
if os.path.isdir(CKPT):
    from peft import PeftModel
    student = PeftModel.from_pretrained(student, CKPT)
student.eval()

rollouts = []
gen_kw = dict(max_new_tokens=MAXNEW, do_sample=True, top_p=0.95, temperature=1.0,
              pad_token_id=tok.pad_token_id)
with torch.no_grad():
    for s in range(0, len(prompts), 16):
        enc = tok(prompts[s:s+16], return_tensors='pt', padding=True,
                  truncation=True, max_length=128).to('cuda')
        out = student.generate(**enc, **gen_kw)
        for b in range(out.shape[0]):
            text = tok.decode(out[b], skip_special_tokens=True)
            rollouts.append(text)
        if (s // 16) % 50 == 0:
            print(f'[refresh] rollout {s+len(gen_kw and [])}/{len(prompts)}', flush=True)
del student
torch.cuda.empty_cache()
print(f'[refresh] {len(rollouts)} rollouts generated', flush=True)

# --- teacher scores rollouts -> cache shards (same format as Phase A) ---
from transformers import BitsAndBytesConfig
teacher = AutoModelForCausalLM.from_pretrained(
    TEACHER, quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type='nf4'), device_map='cuda',
        attn_implementation='sdpa').eval()
os.makedirs(OUT, exist_ok=True)

import time
t0 = time.time()
for start in range(0, len(rollouts), SHARD):
    batch = rollouts[start:start+SHARD]
    enc = tok(batch, return_tensors='pt', padding=True, truncation=True,
              max_length=256).to('cuda')
    tk_ids_l, tk_vals_l = [], []
    with torch.no_grad():
        for cs in range(0, enc['input_ids'].shape[0], FWD_CHUNK):
            sub = {k: v[cs:cs+FWD_CHUNK] for k, v in enc.items()}
            logits = teacher(**sub).logits
            tv_raw, ti = torch.topk(logits[:, :-1], K, dim=-1)
            lse = torch.logsumexp(logits[:, :-1], dim=-1, keepdim=True)
            tv = tv_raw - lse
            tk_ids_l.append(ti.int().cpu())
            tk_vals_l.append(tv.half().cpu())
            del logits, tv_raw, lse, tv, ti
            torch.cuda.empty_cache()
    np.savez_compressed(f'{OUT}/shard_{start//SHARD:05d}.npz',
        input_ids=enc['input_ids'].cpu().numpy().astype(np.int32),
        attention_mask=enc['attention_mask'].cpu().numpy().astype(np.int8),
        topk_ids=torch.cat(tk_ids_l).numpy(),
        topk_logps=torch.cat(tk_vals_l).numpy())
    done = start + len(batch)
    rate = done / (time.time() - t0)
    print(f'[refresh] scored {done}/{len(rollouts)} ({rate:.1f} rows/s)', flush=True)

print(f'[refresh] DONE -> {OUT}', flush=True)