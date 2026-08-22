"""ref_real_attention_v3.py - CORRECT multi-step real attention reference.
Processes positions sequentially: pos0 first (all layers), then pos1 (all layers with cache).
This mirrors what the C probe does.
"""
import sys, json, numpy as np, os
from safetensors.torch import safe_open

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OUT = r"D:/WuBuMM_build/reference_outputs"
SAVE = f"{OUT}/ref_realattn_v3"
os.makedirs(SAVE, exist_ok=True)

H, QH, KVH, HD, FFN = 4096, 32, 8, 128, 12288
ROPE = 1_000_000.0
g = QH // KVH  # 4

LAY = int(sys.argv[1]) if len(sys.argv) > 1 else 0
POS = int(sys.argv[2]) if len(sys.argv) > 2 else 0
MAX_POS = int(sys.argv[3]) if len(sys.argv) > 3 else POS  # process all positions up to MAX_POS

toks = np.fromfile(f"{OUT}/01_tokens.bin", dtype=np.float32).astype(np.int64)
print(f"L{LAY} pos{POS} (process 0..{MAX_POS}) tok0={int(toks[0])} tok1={int(toks[1])}")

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

def forward_layer(l, x, pos, cache_k, cache_v):
    """Run Qwen3 layer l on input x at position pos, using existing per-layer cache.
    Appends this position's K/V to cache, then attends over all cached positions.
    Returns (output_x, cache_k, cache_v).
    cache_k[kvh][p] = K vector for KV head kvh at position p.
    """
    lp = f"model.layers.{l}."
    
    n1 = L(lp + "input_layernorm.weight")
    ln1 = rms(x, n1).astype(np.float32)
    
    Wq = L(lp + "self_attn.q_proj.weight")
    Wk = L(lp + "self_attn.k_proj.weight")
    Wv = L(lp + "self_attn.v_proj.weight")
    Wo = L(lp + "self_attn.o_proj.weight")
    q_norm_w = L(lp + "self_attn.q_norm.weight")
    k_norm_w = L(lp + "self_attn.k_norm.weight")
    
    q = (Wq @ ln1).reshape(QH, HD)
    k = (Wk @ ln1).reshape(KVH, HD)
    v = (Wv @ ln1).reshape(KVH, HD)
    
    for h in range(QH):
        ss = np.mean(q[h]**2)
        q[h] = (q[h] / np.sqrt(ss + 1e-6)) * q_norm_w
    for h in range(KVH):
        ss = np.mean(k[h]**2)
        k[h] = (k[h] / np.sqrt(ss + 1e-6)) * k_norm_w
    
    q = rope(q, pos)
    k = rope(k, pos)
    
    # Append to per-layer cache
    for kvh in range(KVH):
        cache_k[kvh].append(k[kvh].copy())
        cache_v[kvh].append(v[kvh].copy())
    
    # REAL softmax attention over ALL cached positions
    scale = 1.0 / np.sqrt(HD)
    num_pos = len(cache_k[0])  # all KV heads have same number of positions
    attn_out = np.zeros((QH, HD), dtype=np.float32)
    for hh in range(QH):
        kvh = hh // g
        scores = np.array([np.dot(q[hh], cache_k[kvh][p]) * scale 
                          for p in range(num_pos)])
        max_s = scores.max()
        exp_s = np.exp(scores - max_s)
        probs = exp_s / exp_s.sum()
        for p in range(num_pos):
            attn_out[hh] += probs[p] * cache_v[kvh][p]
    
    # Wo projection
    x_attn = Wo @ attn_out.reshape(QH * HD)
    x_after_attn = x + x_attn  # residual
    
    # Save attention output
    attn_out.reshape(QH*HD).astype('<f4').tofile(
        f"{SAVE}/ref_L{l}_pos{POS}_attn_real.bin")
    
    # FFN (SwiGLU)
    n2 = L(lp + "post_attention_layernorm.weight")
    ln2 = rms(x_after_attn, n2).astype(np.float32)
    
    W1 = L(lp + "mlp.gate_proj.weight")
    W3 = L(lp + "mlp.up_proj.weight")
    W2 = L(lp + "mlp.down_proj.weight")
    
    ffn_in = W1 @ ln2
    up_proj = W3 @ ln2
    silu_up = up_proj / (1.0 + np.exp(-up_proj))
    gated = ffn_in * silu_up
    ffn_out = W2 @ gated
    
    x_out = x_after_attn + ffn_out
    
    # Save FFN intermediates
    ffn_in.astype('<f4').tofile(f"{SAVE}/ref_L{l}_pos{POS}_ffn_in_real.bin")
    x_out.astype('<f4').tofile(f"{SAVE}/ref_L{l}_pos{POS}_out_real.bin")
    
    return x_out, cache_k, cache_v

# === MULTI-STEP: process positions 0..MAX_POS sequentially ===
# Initialize per-layer caches: each layer has [KVH] lists, each list starts empty
all_cache_k = []  # all_cache_k[l][kvh] = list of K vectors for layer l, KV head kvh
all_cache_v = []
for l in range(LAY + 1):
    all_cache_k.append([[] for _ in range(KVH)])
    all_cache_v.append([[] for _ in range(KVH)])

# Start with token embedding
emb = L("model.embed_tokens.weight")

# Process each position
for pos in range(MAX_POS + 1):
    tok = int(toks[pos])
    x = emb[tok].astype(np.float32).copy()
    
    # Run through all layers
    for l in range(LAY + 1):
        x, all_cache_k[l], all_cache_v[l] = forward_layer(
            l, x, pos, all_cache_k[l], all_cache_v[l])
    
    print(f"Pos {pos} (tok={tok}): after L{LAY} rms={np.sqrt(np.mean(x**2)):.6f}")

# === COMPARE with C dumps for L{LAY} at pos={POS} ===
c_attn = np.fromfile(f"C:/Users/eman5/WuBuMM/build/dbg_L{LAY}_pos{POS}_attn.bin", dtype=np.float32)
c_gate = np.fromfile(f"C:/Users/eman5/WuBuMM/build/dbg_L{LAY}_pos{POS}_gate.bin", dtype=np.float32)
c_out = np.fromfile(f"C:/Users/eman5/WuBuMM/build/dbg_L{LAY}_pos{POS}_out.bin", dtype=np.float32)
c_postattn = np.fromfile(f"C:/Users/eman5/WuBuMM/build/dbg_L{LAY}_pos{POS}_postattn.bin", dtype=np.float32)

real_attn = np.fromfile(f"{SAVE}/ref_L{LAY}_pos{POS}_attn_real.bin", dtype=np.float32)
real_gate = np.fromfile(f"{SAVE}/ref_L{LAY}_pos{POS}_ffn_in_real.bin", dtype=np.float32)
real_out = np.fromfile(f"{SAVE}/ref_L{LAY}_pos{POS}_out_real.bin", dtype=np.float32)
real_postattn = np.fromfile(f"{SAVE}/ref_L{LAY}_pos{POS}_postattn_real.bin", dtype=np.float32)

hf_attn = np.fromfile(f"{OUT}/ref_stages_mt/ref_L{LAY}_pos{POS}_attn.bin", dtype=np.float32)
hf_gate = np.fromfile(f"{OUT}/ref_stages_mt/ref_L{LAY}_pos{POS}_gate.bin", dtype=np.float32)
hf_out = np.fromfile(f"{OUT}/ref_stages_mt/ref_L{LAY}_pos{POS}_out.bin", dtype=np.float32)

def cossim(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float('nan')
    return float(np.dot(a, b) / (na * nb))

print(f"\n=== L{LAY} pos{POS} comparison (MULTI-STEP reference) ===")
print(f"{'stage':>12} {'C vs Real':>12} {'C vs HF':>12} {'Real vs HF':>12} {'C maxdiff':>12}")
print("-" * 65)

for label, c_arr, real_arr, hf_arr in [
    ("attn",      c_attn,      real_attn,      hf_attn),
    ("postattn",  c_postattn,  real_postattn,  None),
    ("gate",      c_gate,      real_gate,      hf_gate),
    ("out",       c_out,       real_out,       hf_out),
]:
    c_cos_real = cossim(c_arr, real_arr)
    c_cos_hf = cossim(c_arr, hf_arr) if hf_arr is not None else float('nan')
    r_cos_hf = cossim(real_arr, hf_arr) if hf_arr is not None else float('nan')
    c_maxdiff = np.max(np.abs(c_arr - real_arr))
    
    flag = ""
    if c_cos_real < 0.99:
        flag = "  ❌ DIVERGE"
    elif c_cos_real >= 0.9999:
        flag = "  ✅ perfect"
    
    print(f"{label:>12} {c_cos_real:12.6f} {c_cos_hf:12.6f} {r_cos_hf:12.6f} {c_maxdiff:12.2e}{flag}")

print(f"\nC attn[0:3]   = {c_attn[:3]}")
print(f"Real attn[0:3] = {real_attn[:3]}")
print(f"HF attn[0:3]   = {hf_attn[:3]}")
print(f"\nReal vs HF attn cos: {cossim(real_attn, hf_attn):.6f}")
