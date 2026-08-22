"""ref_hf_anchor.py — AUTHORITATIVE ground truth via real HF transformers.
Runs the actual Qwen3ForCausalLM forward over token 151644 with
output_hidden_states=True and prints the post-block norm for each layer
(index 0 = embedding, index 1..N = after layer 0..N-1). This is 100% real
model code — the disambiguator for whether the C engine + numpy ref share a bug.
"""
import torch
from transformers import AutoModelForCausalLM

P = "D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model"
print("loading model (bf16)...", flush=True)
model = AutoModelForCausalLM.from_pretrained(P, dtype=torch.bfloat16,
                                             trust_remote_code=False,
                                             attn_implementation="eager")
model.eval()
print("model loaded", type(model).__name__, flush=True)

tok = 151644
ids = torch.tensor([[tok]])
pos = torch.tensor([[0]])
with torch.no_grad():
    out = model(ids, position_ids=pos, output_hidden_states=True, use_cache=False)
hs = out.hidden_states  # tuple: [emb, L0_out, L1_out, ...]
for i, h in enumerate(hs):
    # h: [1, seq, H]; seq=1
    v = h[0, 0].float()
    nrm = float(torch.sqrt((v * v).sum()))
    label = "emb" if i == 0 else "after L%d" % (i - 1)
    print("%s norm=%.4f" % (label, nrm), flush=True)
