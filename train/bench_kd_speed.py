#!/usr/bin/env python
"""
bench_kd_speed.py — D1 trainer speed A/B harness (run when GPU free).
Variants: baseline | no_ckpt | compile. Measures steps/s over 20 steps each.
Usage: bench_kd_speed.py [variant] ...
"""
import os, sys, time
os.environ.setdefault('HF_HOME', 'E:/WuBuMM/build/hf_cache')
import torch
from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup

STUDENT = 'E:/WuBuMM/weights/Qwen3-0.6B'
B, L, V = 8, 512, 151936

def make_model(no_ckpt=False):
    m = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float16,
                                             attn_implementation='sdpa').cuda()
    if not no_ckpt:
        m.gradient_checkpointing_enable()
    m.enable_input_require_grads()
    from peft import LoraConfig, get_peft_model
    return get_peft_model(m, LoraConfig(
        r=64, lora_alpha=16, lora_dropout=0.05,
        target_modules=['q_proj','k_proj','v_proj','o_proj',
                        'gate_proj','up_proj','down_proj'],
        task_type='CAUSAL_LM'))

def bench(name, fn, steps=20):
    for _ in range(3): fn()          # warmup
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(steps): fn()
    torch.cuda.synchronize()
    dt = (time.time()-t0)/steps
    mem = torch.cuda.max_memory_allocated()/1e9
    print(f'{name}: {dt*1000:.0f} ms/fwd-bwd  peak {mem:.2f} GB')
    torch.cuda.reset_peak_memory_stats()

for variant in sys.argv[1:] or ['baseline','no_ckpt']:
    model = make_model(no_ckpt=(variant=='no_ckpt'))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    ids = torch.randint(0, V, (B, L)).cuda()
    def step():
        out = model(input_ids=ids).logits.float()
        out.sum().backward()
        opt.step(); opt.zero_grad(set_to_none=True)
    if variant == 'compile':
        model.forward = torch.compile(model.forward)
    bench(variant, step)
    del model, opt
    torch.cuda.empty_cache()
