"""ref_real_attention_v2.py - CORRECT real attention reference.
Key insight: each layer has its OWN independent K/V cache.
For L{l} at position pos, we start with EMPTY cache for that layer,
compute K/V from L{l}'s own weights, cache, then attend.
"""
import sys, json, numpy as np, os
from safetensors.torch import safe_open

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OUT = r"D:/WuBuMM_build/reference_outputs"
SAVE = f"{OUT}/ref_realattn_v2"
os.makedirs(SAVE, exist_ok=True)

H, QH, KVH, HD, FFN = 4096, 32, 8, 128, 12288
ROPE = 1_000_000.0
g = QH // KVH  # 4

LAY = int(sys.argv[1]) if len(sys.argv) > 1 else 0
POS = int(sys.argv[2]) if len(sys.argv) > 2 else 0

toks = np.fromfile(f"{OUT}/01_tokens.bin", dtype=np.float32).astype(np.int64)
tok_this = int(toks[POS])
print(f"L{LAY} pos{POS} tok={tok_this}")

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

def forward_layer_full(l, x, pos):
    """Run full Qwen3 layer l on input x at position pos.
    Each layer has its OWN K/V cache (starts empty for each new layer, grows with positions).
    Returns (output_x, cache_k_list, cache_v_list).
    
    IMPORTANT: for L0, the cache starts empty. For L1+, the cache ALSO starts empty —
    each layer has INDEPENDENT caches.
    """
    lp = f"model.layers.{l}."
    
    # Pre-norm RMSNorm
    n1 = L(lp + "input_layernorm.weight")
    ln1 = rms(x, n1).astype(np.float32)
    
    # QKV projection
    Wq = L(lp + "self_attn.q_proj.weight")  # [QH*HD, H]
    Wk = L(lp + "self_attn.k_proj.weight")  # [KVH*HD, H]
    Wv = L(lp + "self_attn.v_proj.weight")  # [KVH*HD, H]
    Wo = L(lp + "self_attn.o_proj.weight")  # [H, QH*HD]
    q_norm_w = L(lp + "self_attn.q_norm.weight")  # [QH*HD] shared
    k_norm_w = L(lp + "self_attn.k_norm.weight")  # [KVH*HD] shared
    
    q = (Wq @ ln1).reshape(QH, HD)  # [QH, HD]
    k = (Wk @ ln1).reshape(KVH, HD)  # [KVH, HD]
    v = (Wv @ ln1).reshape(KVH, HD)  # [KVH, HD]
    
    # QK-norm (per-head, shared weights)
    for h in range(QH):
        ss = np.mean(q[h]**2)
        q[h] = (q[h] / np.sqrt(ss + 1e-6)) * q_norm_w
    for h in range(KVH):
        ss = np.mean(k[h]**2)
        k[h] = (k[h] / np.sqrt(ss + 1e-6)) * k_norm_w
    
    # RoPE on Q and K (NOT V)
    q = rope(q, pos)
    k = rope(k, pos)
    
    # Cache: this layer starts with empty cache, add this position's K/V
    cache_k = [k.copy()]   # list of [KVH, HD] — one per position processed
    cache_v = [v.copy()]
    
    # REAL softmax attention over all cached positions
    scale = 1.0 / np.sqrt(HD)
    attn_out = np.zeros((QH, HD), dtype=np.float32)
    for hh in range(QH):
        kvh = hh // g  # which KV head this query head attends to
        # Collect scores for all cached positions
        scores = np.array([np.dot(q[hh], cache_k[p][kvh]) * scale 
                          for p in range(len(cache_k))])
        max_s = scores.max()
        exp_s = np.exp(scores - max_s)
        probs = exp_s / exp_s.sum()
        # Weighted sum of V vectors
        for p in range(len(cache_k)):
            attn_out[hh] += probs[p] * cache_v[p][kvh]
    
    # Wo projection: x_attn = Wo · attn_out
    x_attn = Wo @ attn_out.reshape(QH * HD)  # [H]
    
    # Residual: x_after_attn = x (pre-attn input) + x_attn
    x_after_attn = x + x_attn
    
    # Save intermediates for comparison
    attn_out.reshape(QH*HD).astype('<f4').tofile(
        f"{SAVE}/ref_L{l}_pos{POS}_attn_real.bin")
    x_after_attn.astype('<f4').tofile(
        f"{SAVE}/ref_L{l}_pos{POS}_postattn_real.bin")
    
    # FFN (SwiGLU): pre-norm on x_after_attn
    n2 = L(lp + "post_attention_layernorm.weight")
    ln2 = rms(x_after_attn, n2).astype(np.float32)
    
    W1 = L(lp + "mlp.gate_proj.weight")  # [FFN, H]
    W3 = L(lp + "mlp.up_proj.weight")    # [FFN, H]
    W2 = L(lp + "mlp.down_proj.weight")  # [H, FFN]
    
    ffn_in = W1 @ ln2       # gate branch: [FFN]
    up_proj = W3 @ ln2      # up branch: [FFN]
    
    # SiLU gate: silu(up) * gate
    silu_up = up_proj / (1.0 + np.exp(-up_proj))
    gated = ffn_in * silu_up
    
    ffn_out = W2 @ gated    # [H]
    
    # Residual: x_out = x_after_attn + ffn_out
    x_out = x_after_attn + ffn_out
    
    # Save FFN intermediates
    ffn_in.astype('<f4').tofile(f"{SAVE}/ref_L{l}_pos{POS}_ffn_in_real.bin")
    ffn_out.astype('<f4').tofile(f"{SAVE}/ref_L{l}_pos{POS}_ffn_out_real.bin")
    x_out.astype('<f4').tofile(f"{SAVE}/ref_L{l}_pos{POS}_out_real.bin")
    
    return x_out, cache_k, cache_v

# === STANDALONE: just compute attention for L{LAY} at pos={POS} ===
# Input: use token embedding directly (for L0) or chain through previous layers
tok_this = int(toks[POS])
emb = L("model.embed_tokens.weight")
x = emb[tok_this].astype(np.float32).copy()
del emb; import gc; gc.collect()

# For L0: use embedding directly
# For L1+: chain through L0, L1, ... L{LAY-1} first
if LAY > 0:
    print(f"Chaining through L0..L{LAY-1}...")
    for l in range(LAY):
        x, _, _ = forward_layer_full(l, x, POS)
        print(f"  After L{l}: rms={np.sqrt(np.mean(x**2)):.6f}, first3={x[:3]}")

# Now run ONLY attention for L{LAY} (full forward but we care about attention output)
print(f"\nRunning L{LAY} at pos={POS}...")
x_out, ck, cv = forward_layer_full(LAY, x, POS)
print(f"L{LAY} output rms={np.sqrt(np.mean(x_out**2)):.6f}, first3={x_out[:3]}")

# === COMPARE with C dumps ===
c_attn = np.fromfile(f"C:/Users/eman5/WuBuMM/build/dbg_L{LAY}_pos{POS}_attn.bin", dtype=np.float32)
c_postattn = np.fromfile(f"C:/Users/eman5/WuBuMM/build/dbg_L{LAY}_pos{POS}_postattn.bin", dtype=np.float32)
c_gate = np.fromfile(f"C:/Users/eman5/WuBuMM/build/dbg_L{LAY}_pos{POS}_gate.bin", dtype=np.float32)
c_out = np.fromfile(f"C:/Users/eman5/WuBuMM/build/dbg_L{LAY}_pos{POS}_out.bin", dtype=np.float32)

real_attn = np.fromfile(f"{SAVE}/ref_L{LAY}_pos{POS}_attn_real.bin", dtype=np.float32)
real_postattn = np.fromfile(f"{SAVE}/ref_L{LAY}_pos{POS}_postattn_real.bin", dtype=np.float32)
real_gate = np.fromfile(f"{SAVE}/ref_L{LAY}_pos{POS}_ffn_in_real.bin", dtype=np.float32)
real_out = np.fromfile(f"{SAVE}/ref_L{LAY}_pos{POS}_out_real.bin", dtype=np.float32)

hf_attn = np.fromfile(f"{OUT}/ref_stages_mt/ref_L{LAY}_pos{POS}_attn.bin", dtype=np.float32)
hf_gate = np.fromfile(f"{OUT}/ref_stages_mt/ref_L{LAY}_pos{POS}_gate.bin", dtype=np.float32)
hf_out = np.fromfile(f"{OUT}/ref_stages_mt/ref_L{LAY}_pos{POS}_out.bin", dtype=np.float32)

def cossim(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float('nan')
    return float(np.dot(a, b) / (na * nb))

print(f"\n=== L{LAY} pos{POS} comparison ===")
print(f"{'stage':>12} {'C vs Real':>12} {'C vs HF':>12} {'C maxdiff':>12}")
print("-" * 50)

for label, c_arr, real_arr, hf_arr in [
    ("attn",      c_attn,      real_attn,      hf_attn),
    ("postattn",  c_postattn,  real_postattn,  None),
    ("gate",      c_gate,      real_gate,      hf_gate),
    ("out",       c_out,       real_out,       hf_out),
]:
    if len(c_arr) != len(real_arr):
        print(f"{label:>12} C_SIZE_MISMATCH")
        continue
    c_cos_real = cossim(c_arr, real_arr)
    c_cos_hf = cossim(c_arr, hf_arr) if hf_arr is not None else float('nan')
    c_maxdiff = np.max(np.abs(c_arr - real_arr))
    
    flag = ""
    if c_cos_real < 0.99:
        flag = "  ❌ DIVERGE from real"
    elif c_cos_real >= 0.9999:
        flag = "  ✅ perfect"
    
    print(f"{label:>12} {c_cos_real:12.6f} {c_cos_hf:12.6f} {c_maxdiff:12.2e}{flag}")

# Show first few values
print(f"\nC attn[0:3]   = {c_attn[:3]}")
print(f"Real attn[0:3] = {real_attn[:3]}")
print(f"HF attn[0:3]   = {hf_attn[:3]}")
