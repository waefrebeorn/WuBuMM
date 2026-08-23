"""ref_real_attn_chain.py - Chain through L0 then compute L1 real attention.
For each layer, input comes from previous layer's OUTPUT (not raw embedding).
"""
import sys, json, numpy as np, os
from safetensors.torch import safe_open

MODEL_DIR = r"D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OUT = r"E:/WuBuMM/build/reference_outputs"
SAVE = f"{OUT}/ref_realattn"
os.makedirs(SAVE, exist_ok=True)

H, QH, KVH, HD, FFN = 4096, 32, 8, 128, 12288
ROPE = 1_000_000.0
g = QH // KVH  # 4

LAY = int(sys.argv[1]) if len(sys.argv) > 1 else 1
POS = int(sys.argv[2]) if len(sys.argv) > 2 else 0

p = f"model.layers.{LAY}."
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

def forward_layer(l, x, pos, cache_k=None, cache_v=None):
    """Run Qwen3 layer l on input x at position pos. Returns (output_x, cache_k, cache_v)."""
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
    v = rope(v, pos)  # NOTE: Qwen3 doesn't rotate V, but let's be safe — check C code
    
    # Cache K/V for this layer (per-layer cache)
    if cache_k is None:
        cache_k_list = [k.copy()]
        cache_v_list = [v.copy()]
    else:
        cache_k_list = list(cache_k) + [k.copy()]
        cache_v_list = list(cache_v) + [v.copy()]
    
    # REAL softmax attention over all cached positions
    scale = 1.0 / np.sqrt(HD)
    attn_out = np.zeros((QH, HD), dtype=np.float32)
    for hh in range(QH):
        kvh = hh // g
        for p_idx in range(len(cache_k_list)):
            score = np.dot(q[hh], cache_k_list[p_idx][kvh]) * scale
            # will compute softmax after collecting all scores
            # store for now
            pass
    
    # Better: collect all scores per head, then softmax
    for hh in range(QH):
        kvh = hh // g
        scores = np.array([np.dot(q[hh], cache_k_list[p][kvh]) * scale 
                          for p in range(len(cache_k_list))])
        max_s = scores.max()
        exp_s = np.exp(scores - max_s)
        probs = exp_s / exp_s.sum()
        for p in range(len(cache_k_list)):
            attn_out[hh] += probs[p] * cache_v_list[p][kvh]
    
    # Wo projection
    x_attn = Wo @ attn_out.reshape(QH * HD)
    
    # Residual: x_after_attn = x + x_attn (pre-norm means residual is added AFTER)
    # Actually Qwen3 is pre-norm: norm -> attn -> residual_add -> norm -> ffn -> residual_add
    x_after_attn = x + x_attn  # [H]
    
    # Save attn_out for comparison
    attn_out.reshape(QH*HD).astype('<f4').tofile(f"{SAVE}/ref_L{l}_pos{POS}_attn_real.bin")
    x_after_attn.astype('<f4').tofile(f"{SAVE}/ref_L{l}_pos{POS}_postattn_real.bin")
    
    # FFN (SwiGLU)
    n2 = L(lp + "post_attention_layernorm.weight")
    ln2 = rms(x_after_attn, n2).astype(np.float32)
    
    W1 = L(lp + "mlp.gate_proj.weight")  # [FFN, H]
    W3 = L(lp + "mlp.up_proj.weight")    # [FFN, H]
    W2 = L(lp + "mlp.down_proj.weight")  # [H, FFN]
    
    ffn_in = W1 @ ln2  # [FFN]
    up_proj = W3 @ ln2  # [FFN]
    
    # SiLU gate: silu(up) * gate
    silu_up = up_proj / (1.0 + np.exp(-up_proj))
    gated = ffn_in * silu_up
    
    ffn_out = W2 @ gated  # [H]
    
    x_out = x_after_attn + ffn_out  # residual
    
    # Save FFN intermediate
    ffn_in.astype('<f4').tofile(f"{SAVE}/ref_L{l}_pos{POS}_ffn_in_real.bin")
    ffn_out.astype('<f4').tofile(f"{SAVE}/ref_L{l}_pos{POS}_ffn_out_real.bin")
    x_out.astype('<f4').tofile(f"{SAVE}/ref_L{l}_pos{POS}_out_real.bin")
    
    return x_out, cache_k_list, cache_v_list

# ---- Chain through layers 0..LAY-1, then compute attention for LAY ----
tok_this = int(toks[POS])  # token at this position

# Start from embedding
emb = L("model.embed_tokens.weight")
x = emb[tok_this].astype(np.float32).copy()
del emb; import gc; gc.collect()

print(f"Starting from embedding for tok={tok_this}, rms={np.sqrt(np.mean(x**2)):.6f}")

# Chain through layers 0..LAY-1
cache_k = None
cache_v = None
for l in range(LAY):
    x, cache_k, cache_v = forward_layer(l, x, POS, cache_k, cache_v)
    print(f"After L{l}: rms={np.sqrt(np.mean(x**2)):.6f}")

# Now compute ONLY attention for LAY (without FFN)
lp = f"model.layers.{LAY}."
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

q = rope(q, POS)
k = rope(k, POS)

# Append to cache
cache_k.append(k)
cache_v.append(v)

# Compute attention for LAY
scale = 1.0 / np.sqrt(HD)
attn_out = np.zeros((QH, HD), dtype=np.float32)
for hh in range(QH):
    kvh = hh // g
    scores = np.array([np.dot(q[hh], cache_k[p][kvh]) * scale 
                      for p in range(len(cache_k))])
    max_s = scores.max()
    exp_s = np.exp(scores - max_s)
    probs = exp_s / exp_s.sum()
    for p in range(len(cache_k)):
        attn_out[hh] += probs[p] * cache_v[p][kvh]

attn_out.reshape(QH*HD).astype('<f4').tofile(f"{SAVE}/ref_L{LAY}_pos{POS}_attn_real.bin")
print(f"Real attn for L{LAY} pos{POS} saved.")

# Compare with C dumps
c_path = f"C:/Users/eman5/WuBuMM/build/dbg_L{LAY}_pos{POS}_attn.bin"
c = np.fromfile(c_path, dtype=np.float32)

if len(c) == QH*HD:
    cos_c_real = np.dot(c, attn_out.reshape(QH*HD)) / (np.linalg.norm(c) * np.linalg.norm(attn_out.reshape(QH*HD)))
    cos_c_stub = np.dot(c, np.fromfile(f"{OUT}/ref_stages_mt/ref_L{LAY}_pos{POS}_attn.bin", dtype=np.float32)) / \
                 (np.linalg.norm(c) * np.linalg.norm(np.fromfile(f"{OUT}/ref_stages_mt/ref_L{LAY}_pos{POS}_attn.bin", dtype=np.float32)))
    
    print(f"\n=== L{LAY} pos{POS} attention comparison ===")
    print(f"C attn[0:3]           = {c[:3]}")
    print(f"Real attn[0:3]        = {attn_out.reshape(QH*HD)[:3]}")
    print(f"HF stub attn[0:3]     = {np.fromfile(f'{OUT}/ref_stages_mt/ref_L{LAY}_pos{POS}_attn.bin', dtype=np.float32)[:3]}")
    print(f"Cos C vs Real: {cos_c_real:.6f}")
    print(f"Cos C vs Stub: {cos_c_stub:.6f}")
    
    if cos_c_real >= 0.99:
        print("\n✅ C attention MATCHES real reference")
    else:
        print(f"\n❌ C attention DIVERGES from real reference (cos={cos_c_real:.6f})")
        print(f"Max diff: {np.max(np.abs(c - attn_out.reshape(QH*HD))):.6f}")
else:
    print(f"C dbg dump not found or wrong size: {c_path} (got {len(c)} floats, expected {QH*HD})")
