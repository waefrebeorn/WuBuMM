#!/usr/bin/env python
"""bench_student_infer.py - 0.6B realtime inference bench (GPU needed).
Targets: prefill 512 tokens <100ms, decode >40 tok/s on 2080S."""
import os, time, torch
os.environ.setdefault('HF_HOME', 'E:/WuBuMM/build/hf_cache')
from transformers import AutoModelForCausalLM

M = 'E:/WuBuMM/weights/Qwen3-0.6B'
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float16,
    attn_implementation='sdpa').cuda().eval()

ids = torch.randint(0, 151936, (1, 512)).cuda()
with torch.no_grad():
    # warmup
    for _ in range(3): model(ids)
    torch.cuda.synchronize(); t0 = time.time()
    N = 20
    for _ in range(N): model(ids).logits[:, -1]
    torch.cuda.synchronize()
    prefill = (time.time()-t0)/N*1000
    print(f'prefill-512: {prefill:.1f} ms')

    # decode speed (greedy, kv-cache via generate)
    out = model.generate(ids[:, :32], max_new_tokens=128, do_sample=False,
                         pad_token_id=151643)
    t0 = time.time()
    for _ in range(3):
        model.generate(ids[:, :32], max_new_tokens=128, do_sample=False,
                       pad_token_id=151643)
    dt = (time.time()-t0)/3
    print(f'decode: {128/dt:.1f} tok/s (incl. 32-tok prefill)')
print(f'REALTIME TARGET: prefill<100ms -> {"PASS" if prefill<100 else "FAIL"}')
