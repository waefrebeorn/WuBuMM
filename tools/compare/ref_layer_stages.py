"""ref_layer_stages.py — dump REAL HF Qwen3 layer-L intermediates for token 0.

Mirrors the 6 coarse stages the C engine's dbg_dump emits, so cmp_layer.py can
cosine-compare C vs reference:
    ln1, attn, postattn, ln2, gate, out

pos = 0 (RoPE identity). Single token, matches the failing C run.
Run:  .venv_wubumm/Scripts/python.exe tools/compare/ref_layer_stages.py --layer 1
"""
import argparse
import numpy as np
import torch
from transformers import Qwen3ForCausalLM

LM = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model"
REF = r"D:/WuBuMM_build/reference_outputs"
QH, KVH, HD = 32, 8, 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    args = ap.parse_args()
    L = args.layer

    toks = np.fromfile(f"{REF}/01_tokens.bin", dtype=np.float32).astype(np.int64)
    ids = torch.tensor([[int(toks[0])]])  # token 0 only (pos 0)

    llm = Qwen3ForCausalLM.from_pretrained(LM, torch_dtype=torch.bfloat16, device_map="cpu")
    llm.eval()

    with torch.no_grad():
        x = llm.model.embed_tokens(ids)  # [1,1,H]
        # run layers 0..L-1 to build the correct input to layer L
        for li in range(L):
            x = llm.model.layers[li](x)[0]
        blk = llm.model.layers[L]
        ln1 = blk.input_layernorm(x)
        q = blk.self_attn.q_proj(ln1).reshape(1, 1, QH, HD)
        q = blk.self_attn.q_norm(q).reshape(1, 1, QH * HD)
        k = blk.self_attn.k_proj(ln1).reshape(1, 1, KVH, HD)
        k = blk.self_attn.k_norm(k).reshape(1, 1, KVH * HD)
        v = blk.self_attn.v_proj(ln1).reshape(1, 1, KVH, HD)
        # pos 0 rope identity; single position -> softmax over 1 = 1
        attn = v.repeat_interleave(QH // KVH, dim=2).reshape(1, 1, QH * HD)
        o = blk.self_attn.o_proj(attn.to(x.dtype))  # [1,1,H]
        postattn = (x + o)[0, 0]
        ln2 = blk.post_attention_layernorm(postattn.reshape(1, 1, -1).to(x.dtype))[0, 0]
        gate = blk.mlp.gate_proj(postattn.reshape(1, 1, -1).to(x.dtype))[0, 0]
        up = blk.mlp.up_proj(postattn.reshape(1, 1, -1).to(x.dtype))[0, 0]
        down = blk.mlp.down_proj((torch.nn.functional.silu(gate) * up).reshape(1, 1, -1).to(x.dtype))[0, 0]
        out = postattn + down

    def save(name, arr):
        a = arr.detach().cpu().to(torch.float32).numpy().astype(np.float32)
        a.tofile(f"{REF}/ref_L{L}_{name}.bin")
        print(f"  {name:10s} rms={np.sqrt(np.mean(a*a)):.5f}")

    save("ln1", ln1[0, 0])
    save("attn", attn[0, 0])
    save("postattn", postattn)
    save("ln2", ln2)
    save("gate", gate)
    save("out", out)
    print(f"ref layer {L} done -> {REF}/ref_L{L}_*.bin")


if __name__ == "__main__":
    main()
