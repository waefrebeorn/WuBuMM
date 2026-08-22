"""ref_stages_multitok.py — HF Qwen3 stage intermediates for pos 0 AND pos 1 (chained).
Memory-safe: one layer at a time. Same semantics as ref_stages_mem_safe.py but
runs pos 0 then pos 1 through the full 36-layer chain, dumping per-position stages.
Dumps: ref_stages_mt/ref_L{L}_pos{P}_{stage}.bin  (P=0 or 1)
"""
import os, json, gc
import numpy as np
from safetensors.torch import safe_open

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OUT = r"D:/WuBuMM_build/reference_outputs"
os.makedirs(OUT, exist_ok=True)

H, QH, KVH, HD, FFN = 4096, 32, 8, 128, 12288
ROPE = 1_000_000.0
g = QH // KVH  # 4

toks = np.fromfile(os.path.join(OUT, "01_tokens.bin"), dtype=np.float32).astype(np.int64)
tok0, tok1 = int(toks[0]), int(toks[1])
print(f"tok0={tok0} tok1={tok1}")

idx = json.load(open(os.path.join(MODEL_DIR, "language_model", "model.safetensors.index.json")))
_INDEX_DIR = os.path.join(MODEL_DIR, "language_model")
_SHARD = {}

def L(name):
    shard = os.path.join(_INDEX_DIR, idx["weight_map"][name])
    if shard not in _SHARD:
        _SHARD[shard] = safe_open(shard, "pt", "cpu")
    return _SHARD[shard].get_tensor(name).float().numpy()

def rms(x, w, eps=1e-6):
    ss = np.mean(x * x)
    return (x / np.sqrt(ss + eps)) * w

def rope(v, pos):
    half = HD // 2
    freqs = 1.0 / (ROPE ** (np.arange(half, dtype=np.float32) * 2.0 / HD))
    ang = pos * freqs
    c = np.cos(ang); s = np.sin(ang)
    out = np.empty_like(v)
    out[:, :half] = v[:, :half] * c - v[:, half:] * s
    out[:, half:] = v[:, half:] * c + v[:, :half] * s
    return out

SAVE = os.path.join(OUT, "ref_stages_mt")
os.makedirs(SAVE, exist_ok=True)

# --- load embedding once ---
emb = L("model.embed_tokens.weight")
x0 = emb[tok0].astype(np.float32).copy()
x1 = emb[tok1].astype(np.float32).copy()
print(f"embed0 rms={np.sqrt(np.mean(x0*x0)):.5f}  embed1 rms={np.sqrt(np.mean(x1*x1)):.5f}")
del emb
gc.collect()

Kc = np.zeros((KVH, HD), dtype=np.float32)
Vc = np.zeros((KVH, HD), dtype=np.float32)

for LAY in range(36):
    p = f"model.layers.{LAY}."
    # load ONE layer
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

    for POS, x in [(0, x0), (1, x1)]:
        # ln1
        ln1 = rms(x, n1).astype(np.float32)
        ln1.astype('<f4').tofile(os.path.join(SAVE, f"ref_L{LAY}_pos{POS}_ln1.bin"))

        # attention
        q = (ln1 @ Wq.T).reshape(QH, HD)
        k = (ln1 @ Wk.T).reshape(KVH, HD)
        v = (ln1 @ Wv.T).reshape(KVH, HD)
        q = rms(q, qn); k = rms(k, kn)
        q = rope(q, POS); k = rope(k, POS)
        Kc[:] = k; Vc[:] = v
        attn_out = np.empty((QH, HD), dtype=np.float32)
        for hh in range(QH):
            attn_out[hh] = Vc[hh // g]
        attn = attn_out.reshape(QH * HD).astype(np.float32)
        attn.astype('<f4').tofile(os.path.join(SAVE, f"ref_L{LAY}_pos{POS}_attn.bin"))

        # postattn
        postattn = (x + attn @ Wo.T).astype(np.float32)
        postattn.astype('<f4').tofile(os.path.join(SAVE, f"ref_L{LAY}_pos{POS}_postattn.bin"))

        # ln2
        ln2 = rms(postattn, n2).astype(np.float32)
        ln2.astype('<f4').tofile(os.path.join(SAVE, f"ref_L{LAY}_pos{POS}_ln2.bin"))

        # gate (fused + raw)
        gate_raw = (ln2 @ W1.T).astype(np.float32)
        up = (ln2 @ W3.T).astype(np.float32)
        fused = (gate_raw * (up / (1.0 + np.exp(-up)))).astype(np.float32)
        fused.astype('<f4').tofile(os.path.join(SAVE, f"ref_L{LAY}_pos{POS}_gate.bin"))
        gate_raw.astype('<f4').tofile(os.path.join(SAVE, f"ref_L{LAY}_pos{POS}_gate_raw.bin"))

        # out
        out = (postattn + fused @ W2.T).astype(np.float32)
        out.astype('<f4').tofile(os.path.join(SAVE, f"ref_L{LAY}_pos{POS}_out.bin"))

        # advance x for next layer
        if POS == 0:
            x0 = out.copy()
        else:
            x1 = out.copy()

        if LAY < 2 or LAY == 35:
            print(f"  L{LAY} pos{POS} ln1 rms={np.sqrt(np.mean(ln1*ln1)):.5f} "
                  f"gate rms={np.sqrt(np.mean(fused*fused)):.5f} "
                  f"out rms={np.sqrt(np.mean(out*out)):.5f} "
                  f"out[0]={out[0]:.5f}")

    # release this layer
    del Wq, Wk, Wv, Wo, W1, W3, W2, n1, n2, qn, kn
    del ln1, q, k, v, attn_out, attn, postattn, ln2, gate_raw, up, fused, out
    gc.collect()

print(f"DONE -> {SAVE}")
