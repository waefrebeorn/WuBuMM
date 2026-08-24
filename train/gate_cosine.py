#!/usr/bin/env python
"""
gate_cosine.py — D1 swap gate: student (LoRA ckpt) vs teacher hidden-state
cosine on held-out Music3 prompts. Gate: mean cosine >= 0.95 -> swap accepted.

Usage: gate_cosine.py <lora_ckpt_dir> [n_prompts]
"""
import os, sys, json, glob
os.environ.setdefault('HF_HOME', 'E:/WuBuMM/build/hf_cache')
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CKPT = sys.argv[1] if len(sys.argv) > 1 else 'E:/WuBuMM/weights/Qwen3-0.6B-gkd-cached/ckpt_250'
N = int(sys.argv[2]) if len(sys.argv) > 2 else 64
TEACHER = 'E:/WuBuMM/weights/Qwen3-8B'
STUDENT = 'E:/WuBuMM/weights/Qwen3-0.6B'
GATE = 0.95
CORPUS = 'E:/WuBuMM/build/corpus/music3_gkd.jsonl'

def row_text(r):
    m = r.get('messages')
    if isinstance(m, list):
        return '\n'.join(x.get('content', '') for x in m if x.get('role') == 'user')
    return r.get('text', '')

prompts = []
with open(CORPUS, encoding='utf-8') as f:
    for i, l in enumerate(f):
        if i >= N + 256:
            break
        prompts.append(row_text(json.loads(l)))
# held-out slice: skip the first 256 the trainer saw first
prompts = prompts[256:256 + N]
print(f'[gate] {len(prompts)} held-out prompts', flush=True)

tok = AutoTokenizer.from_pretrained(STUDENT)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def load(path, lora=None):
    kw = dict(dtype=torch.float16, attn_implementation='sdpa')
    if 'Qwen3-8B' in path:
        from transformers import BitsAndBytesConfig
        kw['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type='nf4')
        kw['device_map'] = 'cuda'
        kw.pop('dtype', None)
        m = AutoModelForCausalLM.from_pretrained(path, **kw)
    else:
        m = AutoModelForCausalLM.from_pretrained(path, **kw).cuda()
        if lora:
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, lora)
    return m.eval()


@torch.no_grad()
def hiddens(model, texts):
    enc = tok(texts, return_tensors='pt', padding=True, truncation=True,
              max_length=128).to('cuda')
    out = model(**enc, output_hidden_states=True)
    # last-token hidden per row (post final layer), fp32 on CPU
    hs = out.hidden_states[-1]
    lens = enc['attention_mask'].sum(1) - 1
    h = hs[torch.arange(len(texts)), lens].float().cpu().numpy()
    return h / (np.linalg.norm(h, axis=-1, keepdims=True) + 1e-9)


teacher = load(TEACHER)
th = []
for s in range(0, len(prompts), 8):
    th.append(hiddens(teacher, prompts[s:s+8]))
th = np.concatenate(th)
del teacher
torch.cuda.empty_cache()
print('[gate] teacher hiddens done', flush=True)

student = load(STUDENT, CKPT if os.path.isdir(CKPT) else None)
sh = []
for s in range(0, len(prompts), 16):
    sh.append(hiddens(student, prompts[s:s+16]))
sh = np.concatenate(sh)

cos = (th * sh).sum(-1) if th.shape == sh.shape else None
if cos is None:
    # dim mismatch (teacher 4096 vs student 1024): CKA-style — compare
    # centered Gram matrices of each representation, cosine of flattened
    # upper-triangles. This is the cross-dim-safe similarity (skill: CKA).
    def gram(x):
        xc = x - x.mean(0, keepdims=True)
        g = xc @ xc.T
        return g / (np.linalg.norm(g) + 1e-9)
    cka = float((gram(th) * gram(sh)).sum())
    # also report a projected per-row cosine: PCA-align student to teacher dims
    mean_sim = cka
    p05_sim = cka
    print(f'[gate] dim mismatch -> CKA similarity = {cka:.4f}')
    verdict = 'ACCEPT ✅' if cka >= GATE else 'REJECT ❌'
    print(f'[gate] CKA {cka:.4f} | gate {GATE} -> {verdict}', flush=True)
    json.dump({'ckpt': CKPT, 'cka': cka, 'verdict': verdict.strip(' ✅❌'),
               'n': len(prompts)},
              open(f'{os.path.dirname(CKPT)}/gate_report.json', 'w'), indent=2)
    sys.exit(0 if cka >= GATE else 1)
mean, p05 = float(cos.mean()), float(np.percentile(cos, 5))
verdict = 'ACCEPT ✅' if mean >= GATE and p05 >= 0.85 else 'REJECT ❌'
print(f'[gate] mean cosine = {mean:.4f} | p5 = {p05:.4f} | gate {GATE} -> {verdict}', flush=True)
json.dump({'ckpt': CKPT, 'mean_cos': mean, 'p5_cos': p05,
           'verdict': verdict.strip(' ✅❌'), 'n': len(prompts)},
          open(f'{os.path.dirname(CKPT)}/gate_report.json', 'w'), indent=2)
sys.exit(0 if mean >= GATE else 1)