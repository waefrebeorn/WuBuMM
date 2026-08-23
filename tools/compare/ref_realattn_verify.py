"""ref_realattn_verify.py - Compute REAL L0 attention for pos0 + pos1.
Multi-step: pos0 first (caches K/V), then pos1 (uses cached K/V, real softmax over 2 positions).
Compare against C dumps to verify the C engine.
Run: .venv_wubumm/Scripts/python.exe tools/compare/ref_realattn_verify.py
"""
import json, numpy as np, os
from safetensors.torch import safe_open

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OUT = r"E:/WuBuMM/build/reference_outputs"
SAVE = f"{OUT}/ref_realattn_verify"
os.makedirs(SAVE, exist_ok=True)

H, QH, KVH, HD, FFN = 4096, 32, 8, 128, 12288
ROPE = 1_000_000.0
g = QH // KVH  # 4

idx = json.load(open(f"{MODEL_DIR}/language_model/model.safetensors.index.json"))
_INDEX_DIR = f"{MODEL_DIR}/language_model"
_SHARD = {}

def L(name):
    shard = f"{_INDEX_DIR}/{idx['weight_map'][name]}"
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

# Load tokens
toks = np.fromfile(f"{OUT}/01_tokens.bin", dtype=np.float32).astype(np.int64)
tok0 = int(toks[0]); tok1 = int(toks[1])
print(f"tok0={tok0}, tok1={tok1}")

# Load L0 weights
p0 = "model.layers.0."
n1_w = L(p0 + "input_layernorm.weight")
Wq = L(p0 + "self_attn.q_proj.weight")
Wk = L(p0 + "self_attn.k_proj.weight")
Wv = L(p0 + "self_attn.v_proj.weight")
Wo = L(p0 + "self_attn.o_proj.weight")
q_norm_w = L(p0 + "self_attn.q_norm.weight")
k_norm_w = L(p0 + "self_attn.k_norm.weight")
n2_w = L(p0 + "post_attention_layernorm.weight")
W1 = L(p0 + "mlp.gate_proj.weight")
W3 = L(p0 + "mlp.up_proj.weight")
W2 = L(p0 + "mlp.down_proj.weight")

# STEP 1: pos0 through L0
print("\n=== STEP 1: pos0 through L0 ===")
emb = L("model.embed_tokens.weight")
x0 = emb[tok0].astype(np.float32).copy()

ln1_0 = rms(x0, n1_w).astype(np.float32)
ln1_0.astype('<f4').tofile(f"{SAVE}/ref_L0_pos0_ln1_real.bin")

q0 = (Wq @ ln1_0).reshape(QH, HD)
k0 = (Wk @ ln1_0).reshape(KVH, HD)
v0 = (Wv @ ln1_0).reshape(KVH, HD)

for h in range(QH):
    ss = np.mean(q0[h]**2); q0[h] = (q0[h] / np.sqrt(ss + 1e-6)) * q_norm_w
for h in range(KVH):
    ss = np.mean(k0[h]**2); k0[h] = (k0[h] / np.sqrt(ss + 1e-6)) * k_norm_w

q0 = rope(q0, 0); k0 = rope(k0, 0)
q0.astype('<f4').tofile(f"{SAVE}/ref_L0_pos0_q_real.bin")
k0.astype('<f4').tofile(f"{SAVE}/ref_L0_pos0_k_real.bin")
v0.astype('<f4').tofile(f"{SAVE}/ref_L0_pos0_v_real.bin")

k_cache = [k0.copy()]; v_cache = [v0.copy()]

# pos0: 1 cached position, softmax=1.0
scale = 1.0 / np.sqrt(HD)
attn_out_0 = np.zeros((QH, HD), dtype=np.float32)
for hh in range(QH):
    attn_out_0[hh] = v_cache[0][hh // g]
attn_out_0.reshape(QH*HD).astype('<f4').tofile(f"{SAVE}/ref_L0_pos0_attn_real.bin")

x_attn_0 = Wo @ attn_out_0.reshape(QH*HD)
x_after_attn_0 = x0 + x_attn_0

ln2_0 = rms(x_after_attn_0, n2_w).astype(np.float32)
ffn_in_0 = W1 @ ln2_0; up_0 = W3 @ ln2_0
silu_up_0 = up_0 / (1.0 + np.exp(-up_0))
gated_0 = ffn_in_0 * silu_up_0; ffn_out_0 = W2 @ gated_0
x_out_0 = x_after_attn_0 + ffn_out_0
x_out_0.astype('<f4').tofile(f"{SAVE}/ref_L0_pos0_out_real.bin")
print(f"pos0 after L0: rms={np.sqrt(np.mean(x_out_0**2)):.6f}")

# STEP 2: pos1 through L0 (with cached K/V)
print("\n=== STEP 2: pos1 through L0 (with cache) ===")
x1 = emb[tok1].astype(np.float32).copy()
ln1_1 = rms(x1, n1_w).astype(np.float32)
ln1_1.astype('<f4').tofile(f"{SAVE}/ref_L0_pos1_ln1_real.bin")

q1 = (Wq @ ln1_1).reshape(QH, HD)
k1 = (Wk @ ln1_1).reshape(KVH, HD)
v1 = (Wv @ ln1_1).reshape(KVH, HD)

for h in range(QH):
    ss = np.mean(q1[h]**2); q1[h] = (q1[h] / np.sqrt(ss + 1e-6)) * q_norm_w
for h in range(KVH):
    ss = np.mean(k1[h]**2); k1[h] = (k1[h] / np.sqrt(ss + 1e-6)) * k_norm_w

q1 = rope(q1, 1); k1 = rope(k1, 1)
q1.astype('<f4').tofile(f"{SAVE}/ref_L0_pos1_q_real.bin")
k1.astype('<f4').tofile(f"{SAVE}/ref_L0_pos1_k_real.bin")
v1.astype('<f4').tofile(f"{SAVE}/ref_L0_pos1_v_real.bin")

k_cache.append(k1.copy()); v_cache.append(v1.copy())

# REAL attention for pos1: 2 cached positions, softmax over both
attn_out_1 = np.zeros((QH, HD), dtype=np.float32)
for hh in range(QH):
    kvh = hh // g
    scores = np.array([np.dot(q1[hh], k_cache[p][kvh]) * scale for p in range(2)])
    max_s = scores.max()
    exp_s = np.exp(scores - max_s)
    probs = exp_s / exp_s.sum()
    for p in range(2):
        attn_out_1[hh] += probs[p] * v_cache[p][kvh]
attn_out_1.reshape(QH*HD).astype('<f4').tofile(f"{SAVE}/ref_L0_pos1_attn_real.bin")

x_attn_1 = Wo @ attn_out_1.reshape(QH*HD)
x_after_attn_1 = x1 + x_attn_1
ln2_1 = rms(x_after_attn_1, n2_w).astype(np.float32)
ffn_in_1 = W1 @ ln2_1; up_1 = W3 @ ln2_1
silu_up_1 = up_1 / (1.0 + np.exp(-up_1))
gated_1 = ffn_in_1 * silu_up_1; ffn_out_1 = W2 @ gated_1
x_out_1 = x_after_attn_1 + ffn_out_1
print(f"pos1 after L0: rms={np.sqrt(np.mean(x_out_1**2)):.6f}")

# COMPARE with C dumps
C = "C:/Users/eman5/WuBuMM/build"
def cossim(a, b):
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0: return float('nan')
    return float(np.dot(a, b) / (na * nb))

for pos, label in [(0, "pos0"), (1, "pos1")]:
    print(f"\n{'='*60}\n  L0 {label} comparison\n{'='*60}")
    for stage, c_file, real_file in [
        ("ln1",  f"{C}/dbg_L0_{label}_ln1.bin",  f"{SAVE}/ref_L0_{label}_ln1_real.bin"),
        ("attn", f"{C}/dbg_L0_{label}_attn.bin", f"{SAVE}/ref_L0_{label}_attn_real.bin"),
        ("out",  f"{C}/dbg_L0_{label}_out.bin",  f"{SAVE}/ref_L0_{label}_out_real.bin"),
    ]:
        try:
            c_data = np.fromfile(c_file, dtype=np.float32)
            r_data = np.fromfile(real_file, dtype=np.float32)
            cos = cossim(c_data, r_data)
            md = np.max(np.abs(c_data - r_data))
            flag = "OK" if cos >= 0.9999 else ("FAIL" if cos < 0.99 else "~")
            print(f"  {stage:8s} cos={cos:.8f} maxdiff={md:.2e} {flag}")
        except FileNotFoundError as e:
            print(f"  {stage:8s} NOT FOUND: {e}")
    
    print(f"  --- vs HF stub ---")
    for stage in ["attn", "out"]:
        try:
            c_data = np.fromfile(f"{C}/dbg_L0_{label}_{stage}.bin", dtype=np.float32)
            hf_data = np.fromfile(f"{OUT}/ref_stages_mt/ref_L0_{label}_{stage}.bin", dtype=np.float32)
            print(f"  {stage:8s} C vs HF stub: cos={cossim(c_data, hf_data):.8f}")
        except FileNotFoundError:
            pass

print("\n=== Summary ===")
c_attn_p1 = np.fromfile(f"{C}/dbg_L0_pos1_attn.bin", dtype=np.float32)
real_attn_p1 = np.fromfile(f"{SAVE}/ref_L0_pos1_attn_real.bin", dtype=np.float32)
hf_attn_p1 = np.fromfile(f"{OUT}/ref_stages_mt/ref_L0_pos1_attn.bin", dtype=np.float32)
print(f"L0 pos1 attn: C vs REAL = {cossim(c_attn_p1, real_attn_p1):.8f}")
print(f"L0 pos1 attn: C vs HF stub = {cossim(c_attn_p1, hf_attn_p1):.8f}")
print(f"REAL vs HF stub = {cossim(real_attn_p1, hf_attn_p1):.8f}")
print(f"\nC attn[0:3]   = {c_attn_p1[:3]}")
print(f"REAL attn[0:3] = {real_attn_p1[:3]}")
print(f"HF attn[0:3]   = {hf_attn_p1[:3]}")
