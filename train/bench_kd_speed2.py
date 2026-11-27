#!/usr/bin/env python
"""
bench_kd_speed2.py — REALISTIC KD trainer speed A/B (fixed).
Uses the actual memory-efficient kd_loss (gather-K + LSE, no full-vocab backward)
instead of sum().backward() over the full logits. Variants: baseline | no_ckpt.
"""
import os, sys, time
os.environ.setdefault('HF_HOME', 'E:/WuBuMM/build/hf_cache')
import torch
from transformers import AutoModelForCausalLM

STUDENT = 'E:/WuBuMM/weights/Qwen3-0.6B'
B, L, V, K = 8, 512, 151936, 10

def make_model(no_ckpt=False):
    m = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float16,
                                             attn_implementation='sdpa').cuda()
    if not no_ckpt:
        m.gradient_checkpointing_enable()
        m.enable_input_require_grads()
    from peft import LoraConfig, get_peft_model
    return get_peft_model(m, LoraConfig(
        r=64, lora_alpha=32, lora_dropout=0.05,
        target_modules=['q_proj','k_proj','v_proj','o_proj',
                        'gate_proj','up_proj','down_proj'],
        use_rslora=True, task_type='CAUSAL_LM'))

def kd_loss_mem_eff(student_logits, tk_ids, tk_logps):
    logits = student_logits[:, :-1]
    lse_s = torch.logsumexp(logits.float(), dim=-1)
    g_raw = logits.gather(-1, tk_ids[:, :logits.shape[1]]).float()
    g = g_raw - lse_s.unsqueeze(-1)
    pt = tk_logps[:, :logits.shape[1]].exp()
    kl_fkl = (pt * (tk_logps[:, :logits.shape[1]] - g)).sum(-1)
    srkl = -(torch.exp(g) * g).sum(-1)
    kl = kl_fkl + 0.3 * srkl
    return kl.mean()

def bench(name, fn, steps=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(steps): fn()
    torch.cuda.synchronize()
    dt = (time.time()-t0)/steps
    print(f'{name}: {dt*1000:.0f} ms/microbatch  peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB', flush=True)
    torch.cuda.reset_peak_memory_stats()

for variant in sys.argv[1:] or ['baseline','no_ckpt']:
    model = make_model(no_ckpt=(variant=='no_ckpt'))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, fused=True)
    ids = torch.randint(0, V, (B, L)).cuda()
    tk_ids = torch.randint(0, V, (B, L-1, K)).cuda()
    tlp = torch.log_softmax(torch.randn(B, L-1, K).cuda(), -1)
    def step():
        out = model(input_ids=ids).logits
        loss = kd_loss_mem_eff(out, tk_ids, tlp) / 4
        loss.backward()
        opt.step(); opt.zero_grad(set_to_none=True)
    if variant == 'compile':
        model.forward = torch.compile(model.forward)
    bench(variant, step)
    del model, opt
    torch.cuda.empty_cache()
print('BENCH_DONE', flush=True)
