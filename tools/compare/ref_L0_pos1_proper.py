"""ref_L0_pos1_proper.py — proper HF L0 forward for pos 0 AND pos 1 with real 2-position GQA.
Uses full softmax attention over cached positions (not V-replication).
Compares vs C dbg_L0_{stage}.bin which is pos1 data (last run).
"""
import os, json, numpy as np
from safetensors.torch import safe_open

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
P = os.path.join(MODEL_DIR, "language_model")
import os
idx = json.load(open(os.path.join(P, "model.safetensors.index.json")))
_SHARD = {}
def L(name):
    shard = os.path.join(P, idx["weight_map"][name])
    if shard not in _SHARD:
        _SHARD[shard] = safe_open(shard, "pt", "cpu")
    return _SHARD[shard].get_tensor(name).float().numpy()

H, QH, KVH, HD, FFN = 4096, 32, 8, 128, 12288
ROPE = 1_000_000.0
g = QH // KVH  # 4
SCALE = 1.0 / np.sqrt(HD)

toks = np.fromfile(os.path.join("E:/WuBuMM/build/reference_outputs", "01_tokens.bin"), dtype=np.float32).astype(np.int64)
tok0, tok1 = int(toks[0]), int(toks[1])
print(f"tok0={tok0} tok1={tok1}")

# Load L0 weights
p = "model.layers.0."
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

emb = L("model.embed_tokens.weight")
x0 = emb[tok0].astype(np.float32).copy()
x1 = emb[tok1].astype(np.float32).copy()
print(f"embed0 rms={np.sqrt(np.mean(x0**2)):.5f}  embed1 rms={np.sqrt(np.mean(x1**2)):.5f}")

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

SAVE = os.path.join("E:/WuBuMM/build/reference_outputs", "ref_L0_pos1_proper")
os.makedirs(SAVE, exist_ok=True)

# ---- Position 0 ----
print("\n=== Position 0 (proper GQA, 1 position) ===")
ln1_0 = rms(x0, n1).astype(np.float32)
ln1_0.astype('<f4').tofile(os.path.join(SAVE, "ref_L0_pos0_ln1.bin"))

q0 = (ln1_0 @ Wq.T).reshape(QH, HD)
k0 = (ln1_0 @ Wk.T).reshape(KVH, HD)
v0 = (ln1_0 @ Wv.T).reshape(KVH, HD)
q0 = rms(q0, qn); k0 = rms(k0, kn)
q0 = rope(q0, 0); k0 = rope(k0, 0)

Kc = k0.copy()  # [KVH, HD]
Vc = v0.copy()
# Real softmax over 1 position: score = scale * q @ k, softmax = 1.0
attn_out_0 = np.empty((QH, HD), dtype=np.float32)
for hh in range(QH):
    kvh = hh // g
    sc = SCALE * (q0[hh] @ Kc[kvh])
    attn_out_0[hh] = Vc[kvh]  # softmax over 1 = 1.0
attn_0 = attn_out_0.reshape(QH * HD).astype(np.float32)
attn_0.astype('<f4').tofile(os.path.join(SAVE, "ref_L0_pos0_attn.bin"))

postattn_0 = (x0 + attn_0 @ Wo.T).astype(np.float32)
postattn_0.astype('<f4').tofile(os.path.join(SAVE, "ref_L0_pos0_postattn.bin"))

ln2_0 = rms(postattn_0, n2).astype(np.float32)
ln2_0.astype('<f4').tofile(os.path.join(SAVE, "ref_L0_pos0_ln2.bin"))

gate_raw_0 = (ln2_0 @ W1.T).astype(np.float32)
up_0 = (ln2_0 @ W3.T).astype(np.float32)
fused_0 = (gate_raw_0 * (up_0 / (1.0 + np.exp(-up_0)))).astype(np.float32)
fused_0.astype('<f4').tofile(os.path.join(SAVE, "ref_L0_pos0_gate.bin"))
gate_raw_0.astype('<f4').tofile(os.path.join(SAVE, "ref_L0_pos0_gate_raw.bin"))

out_0 = (postattn_0 + fused_0 @ W2.T).astype(np.float32)
out_0.astype('<f4').tofile(os.path.join(SAVE, "ref_L0_pos0_out.bin"))
print(f"  L0 pos0 out rms={np.sqrt(np.mean(out_0**2)):.5f}  out[0]={out_0[0]:.5f}")

# ---- Position 1 (with cached K/V from position 0) ----
print("\n=== Position 1 (proper GQA, 2 positions: 0 + 1) ===")
ln1_1 = rms(x1, n1).astype(np.float32)
ln1_1.astype('<f4').tofile(os.path.join(SAVE, "ref_L0_pos1_ln1.bin"))

q1 = (ln1_1 @ Wq.T).reshape(QH, HD)
k1 = (ln1_1 @ Wk.T).reshape(KVH, HD)
v1 = (ln1_1 @ Wv.T).reshape(KVH, HD)
q1 = rms(q1, qn); k1 = rms(k1, kn)
q1 = rope(q1, 1); k1 = rope(k1, 1)

# Cache position 1's K/V (now cache has pos0 and pos1)
Kc = np.stack([k0, k1])  # [2, KVH, HD] — but we need [KVH, 2, HD]
# Actually: for each KV head, we have 2 positions
# Let me restructure: Kc[kvh, pos, :] = k at that KV head and position
Kc_pos = np.zeros((KVH, 2, HD), dtype=np.float32)
Vc_pos = np.zeros((KVH, 2, HD), dtype=np.float32)
Kc_pos[:, 0, :] = k0
Kc_pos[:, 1, :] = k1
Vc_pos[:, 0, :] = v0
Vc_pos[:, 1, :] = v1

attn_out_1 = np.empty((QH, HD), dtype=np.float32)
scores = np.zeros(2, dtype=np.float32)
for hh in range(QH):
    kvh = hh // g
    # score for each position
    for p in range(2):
        scores[p] = SCALE * np.dot(q1[hh], Kc_pos[kvh, p])
    # softmax
    max_s = scores.max()
    exp_s = np.exp(scores - max_s)
    w = exp_s / exp_s.sum()
    # weighted V
    attn_out_1[hh] = w[0] * Vc_pos[kvh, 0] + w[1] * Vc_pos[kvh, 1]

attn_1 = attn_out_1.reshape(QH * HD).astype(np.float32)
attn_1.astype('<f4').tofile(os.path.join(SAVE, "ref_L0_pos1_attn.bin"))
print(f"  attn rms={np.sqrt(np.mean(attn_1**2)):.5f}  first3={attn_1[:3].tolist()}")
print(f"  scores L0 pos1 (first 4 query heads):")
for hh in range(4):
    kvh = hh // g
    sc0 = SCALE * np.dot(q1[hh], Kc_pos[kvh, 0])
    sc1 = SCALE * np.dot(q1[hh], Kc_pos[kvh, 1])
    max_s = max(sc0, sc1)
    e0 = np.exp(sc0 - max_s); e1 = np.exp(sc1 - max_s)
    w0 = e0 / (e0 + e1); w1 = e1 / (e0 + e1)
    print(f"    hh={hh} kvh={kvh} sc0={sc0:.4f} sc1={sc1:.4f} w0={w0:.4f} w1={w1:.4f}")

postattn_1 = (x1 + attn_1 @ Wo.T).astype(np.float32)
postattn_1.astype('<f4').tofile(os.path.join(SAVE, "ref_L0_pos1_postattn.bin"))

ln2_1 = rms(postattn_1, n2).astype(np.float32)
ln2_1.astype('<f4').tofile(os.path.join(SAVE, "ref_L0_pos1_ln2.bin"))

gate_raw_1 = (ln2_1 @ W1.T).astype(np.float32)
up_1 = (ln2_1 @ W3.T).astype(np.float32)
fused_1 = (gate_raw_1 * (up_1 / (1.0 + np.exp(-up_1)))).astype(np.float32)
fused_1.astype('<f4').tofile(os.path.join(SAVE, "ref_L0_pos1_gate.bin"))
gate_raw_1.astype('<f4').tofile(os.path.join(SAVE, "ref_L0_pos1_gate_raw.bin"))

out_1 = (postattn_1 + fused_1 @ W2.T).astype(np.float32)
out_1.astype('<f4').tofile(os.path.join(SAVE, "ref_L0_pos1_out.bin"))
print(f"  L0 pos1 out rms={np.sqrt(np.mean(out_1**2)):.5f}  out[0]={out_1[0]:.5f}")

# ---- Compare vs C (dbg_L0_*.bin = pos1 data) ----
print("\n=== Comparison: C dbg_L0_*.bin vs HF ref_L0_pos1_*.bin ===")
C_DIR = r"C:/Users/eman5/WuBuMM/build"
for name, n in [("ln1", H), ("attn", H), ("postattn", H), ("ln2", H), ("gate", FFN), ("out", H)]:
    a = np.fromfile(f"{C_DIR}/dbg_L0_{name}.bin", dtype=np.float32)
    b = np.fromfile(os.path.join(SAVE, f"ref_L0_pos1_{name}.bin"), dtype=np.float32)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    ma = float(np.max(np.abs(a - b)))
    c_rms = float(np.sqrt(np.mean(a**2)))
    hf_rms = float(np.sqrt(np.mean(b**2)))
    flag = "  <<< DIVERGED" if (cos < 0.99 or ma > 0.01) else "  OK"
    print(f"  {name:10s} cos={cos:.6f}  maxabs={ma:.6f}  C_rms={c_rms:.5f}  HF_rms={hf_rms:.5f}  first3_C={a[:3].tolist()}  first3_HF={b[:3].tolist()}{flag}")
