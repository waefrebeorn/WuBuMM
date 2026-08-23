"""ref_stages_mem_safe.py — dump HF Qwen3 L0..L35 stage intermediates for token 0.
Memory-safe: loads ONE layer's weights at a time, processes, dumps, releases.
Mirrors C engine dbg_dump semantics EXACTLY (same as ref_stages_safetensors.py):
  ln1       = RMSNorm(x, n1)                        # post-input-layernorm [H]
  attn      = GQA attn_out (pre-Wo, v replicated)   # [QH*HD]
  postattn  = x + Wo·attn_out                       # residual add [H]
  ln2       = RMSNorm(postattn, n2)                 # post-attention-layernorm [H]
  gate      = (w1@ln2) * silu(w3@ln2)              # FUSED — matches C's ffn_in dump [FFN]
  gate_raw  = w1@ln2                               # RAW gate_proj, for w1 weight verification [FFN]
  out       = postattn + w2·(gate*silu(up))         # [H]
No transformers tokenizer import — loads 01_tokens.bin via numpy.
"""
import os, sys, json, gc
import numpy as np
from safetensors.torch import safe_open

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OUT = r"E:/WuBuMM/build/reference_outputs"
os.makedirs(OUT, exist_ok=True)

H, QH, KVH, HD, FFN = 4096, 32, 8, 128, 12288
ROPE = 1_000_000.0
g = QH // KVH  # 4

# --- load 01_tokens.bin (no tokenizer needed) ---
toks = np.fromfile(os.path.join(OUT, "01_tokens.bin"), dtype=np.float32).astype(np.int64)
print("01_tokens:", toks.shape[0], "first:", int(toks[0]))
tok = int(toks[0])

# --- load index ---
idx = json.load(open(os.path.join(MODEL_DIR, "language_model", "model.safetensors.index.json")))
_INDEX_DIR = os.path.join(MODEL_DIR, "language_model")

# shard cache: keep safetensors file handles open across layers (mmapped, cheap)
_SHARD = {}

def L(name):
    shard = os.path.join(_INDEX_DIR, idx["weight_map"][name])
    if shard not in _SHARD:
        _SHARD[shard] = safe_open(shard, "pt", "cpu")
    return _SHARD[shard].get_tensor(name).float().numpy()

def rms(x, w, eps=1e-6):
    ss = np.mean(x * x)
    norm = np.sqrt(ss + eps)
    return (x / norm) * w

def rope(v, pos):
    half = HD // 2
    freqs = 1.0 / (ROPE ** (np.arange(half, dtype=np.float32) * 2.0 / HD))
    ang = pos * freqs
    c = np.cos(ang); s = np.sin(ang)
    out = np.empty_like(v)
    out[:, :half] = v[:, :half] * c - v[:, half:] * s
    out[:, half:] = v[:, half:] * c + v[:, :half] * s
    return out

emb = L("model.embed_tokens.weight")
x = emb[tok].astype(np.float32).copy()
print("embed rms:", float(np.sqrt(np.mean(x * x))), "x[0]:", x[0])
del emb
gc.collect()

Kc = np.zeros((KVH, HD), dtype=np.float32)
Vc = np.zeros((KVH, HD), dtype=np.float32)
SAVE = os.path.join(OUT, "ref_stages")
os.makedirs(SAVE, exist_ok=True)

for LAY in range(36):
    p = f"model.layers.{LAY}."
    # ---- load ONE layer's weights ----
    Wq = L(p + "self_attn.q_proj.weight")
    Wk = L(p + "self_attn.k_proj.weight")
    Wv = L(p + "self_attn.v_proj.weight")
    Wo = L(p + "self_attn.o_proj.weight")
    W1 = L(p + "mlp.gate_proj.weight")
    W3 = L(p + "mlp.up_proj.weight")
    W2 = L(p + "mlp.down_proj.weight")
    n1 = L(p + "input_layernorm.weight")
    n2 = L(p + "post_attention_layernorm.weight")
    qn = L(p + "self_attn.q_norm.weight")
    kn = L(p + "self_attn.k_norm.weight")

    # ---- Stage 1: ln1 ----
    ln1 = rms(x, n1).astype(np.float32)
    ln1.astype('<f4').tofile(os.path.join(SAVE, f"ref_L{LAY}_ln1.bin"))
    print(f"  L{LAY} ln1 rms={np.sqrt(np.mean(ln1*ln1)):.5f}")

    # ---- Stage 2: attention (attn_out = v replicated; single pos => softmax 1) ----
    q = ln1 @ Wq.T
    k = ln1 @ Wk.T
    v = ln1 @ Wv.T
    q = q.reshape(QH, HD); k = k.reshape(KVH, HD); v = v.reshape(KVH, HD)
    q = rms(q, qn); k = rms(k, kn)
    q = rope(q, 0); k = rope(k, 0)
    Kc[:] = k; Vc[:] = v
    attn_out = np.empty((QH, HD), dtype=np.float32)
    for hh in range(QH):
        kvh = hh // g
        attn_out[hh] = Vc[kvh]
    attn = attn_out.reshape(QH * HD).astype(np.float32)
    attn.astype('<f4').tofile(os.path.join(SAVE, f"ref_L{LAY}_attn.bin"))
    print(f"  L{LAY} attn rms={np.sqrt(np.mean(attn*attn)):.5f} first3={attn[:3].tolist()}")

    # ---- Stage 3: postattn (residual=x_before_ln1 + Wo·attn_out) ----
    wo_out = attn @ Wo.T  # [QH*HD] -> [H]
    postattn = (x + wo_out).astype(np.float32)
    postattn.astype('<f4').tofile(os.path.join(SAVE, f"ref_L{LAY}_postattn.bin"))
    print(f"  L{LAY} postattn rms={np.sqrt(np.mean(postattn*postattn)):.5f} first3={postattn[:3].tolist()}")

    # ---- Stage 4: ln2 ----
    ln2 = rms(postattn, n2).astype(np.float32)
    ln2.astype('<f4').tofile(os.path.join(SAVE, f"ref_L{LAY}_ln2.bin"))
    print(f"  L{LAY} ln2 rms={np.sqrt(np.mean(ln2*ln2)):.5f} first3={ln2[:3].tolist()}")

    # ---- Stage 5: gate (FUSED: gate_proj * silu(up_proj)) — matches C's ffn_in dump ----
    gate_raw = (ln2 @ W1.T).astype(np.float32)
    up = (ln2 @ W3.T).astype(np.float32)
    fused_gate = (gate_raw * (up / (1.0 + np.exp(-up)))).astype(np.float32)
    fused_gate.astype('<f4').tofile(os.path.join(SAVE, f"ref_L{LAY}_gate.bin"))
    gate_raw.astype('<f4').tofile(os.path.join(SAVE, f"ref_L{LAY}_gate_raw.bin"))
    print(f"  L{LAY} gate(fused) rms={np.sqrt(np.mean(fused_gate*fused_gate)):.5f} first3={fused_gate[:3].tolist()}")
    print(f"  L{LAY} gate_raw  rms={np.sqrt(np.mean(gate_raw*gate_raw)):.5f} first3={gate_raw[:3].tolist()}")

    # ---- Stage 6: out ----
    down = (fused_gate @ W2.T).astype(np.float32)
    out = (postattn + down).astype(np.float32)
    out.astype('<f4').tofile(os.path.join(SAVE, f"ref_L{LAY}_out.bin"))
    print(f"  L{LAY} out rms={np.sqrt(np.mean(out*out)):.5f} first3={out[:3].tolist()}")

    # advance x for next layer
    x = out.copy()

    # ---- RELEASE this layer's weights before next ----
    del Wq, Wk, Wv, Wo, W1, W3, W2, n1, n2, qn, kn
    del ln1, q, k, v, attn_out, attn, wo_out, postattn, ln2
    del gate_raw, up, fused_gate, down, out
    gc.collect()

print("DONE ->", SAVE)
