"""ref_hf_stages.py — AUTHORITATIVE per-stage ground truth via real HF hooks.
Uses forward hooks to capture EXACTLY the C engine's dbg_dump stage semantics:
  ln1      = output of block.input_layernorm            (RMSNorm(x) before attn)
  attn     = output of block.self_attn.o_proj           (Wo·attn_out, pre residual)
  postattn = INPUT to block.post_attention_layernorm    (residual + attn_out)
  ln2      = output of block.post_attention_layernorm   (RMSNorm(postattn) before FFN)
  out      = output of the whole decoder block          (residual2 + mlp)
This is REAL model code (modeling_qwen3.py), so it is the disambiguator that
replaces the buggy hand-rolled numpy stage refs.
Dumps E:/WuBuMM/verify/hf_L{l}_pos0_{stage}.bin for the requested layers.
"""
import os, torch
from transformers import AutoModelForCausalLM

P = "D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model"
OUT = "E:/WuBuMM/verify"
os.makedirs(OUT, exist_ok=True)
LAYERS = (5, 6)

print("loading model (bf16)...", flush=True)
model = AutoModelForCausalLM.from_pretrained(P, dtype=torch.bfloat16,
                                             trust_remote_code=False,
                                             attn_implementation="eager")
model.eval()
print("model loaded", type(model).__name__, flush=True)

captured = {}

def make_hook(stage, l, pre=False):
    if pre:
        def hook(module, args):
            captured[(l, stage)] = args[0].detach()
    else:
        def hook(module, inp, out):
            captured[(l, stage)] = out.detach()
    return hook

handles = []
for l in LAYERS:
    b = model.model.layers[l]
    handles.append(b.input_layernorm.register_forward_hook(make_hook("ln1", l)))
    # attn = GQA output BEFORE o_proj -> capture o_proj INPUT (pre-hook)
    handles.append(b.self_attn.o_proj.register_forward_pre_hook(make_hook("attn", l, pre=True)))
    # postattn = input to post_attention_layernorm
    handles.append(b.post_attention_layernorm.register_forward_pre_hook(make_hook("postattn", l, pre=True)))
    handles.append(b.post_attention_layernorm.register_forward_hook(make_hook("ln2", l)))
    handles.append(b.register_forward_hook(make_hook("out", l)))

tok = 151644
ids = torch.tensor([[tok]])
pos = torch.tensor([[0]])
with torch.no_grad():
    model(ids, position_ids=pos, use_cache=False)

STAGES = ["ln1", "attn", "postattn", "ln2", "out"]
for l in LAYERS:
    for st in STAGES:
        t = captured.get((l, st))
        if t is None:
            print("MISSING hf_L%d_pos0_%s" % (l, st)); continue
        v = t.reshape(-1).float()
        nrm = float(torch.sqrt((v * v).sum()))
        v.numpy().tofile("%s/hf_L%d_pos0_%s.bin" % (OUT, l, st))
        print("hf_L%d_pos0_%-9s norm=%.4f" % (l, st, nrm), flush=True)
for h in handles:
    h.remove()
print("done")
