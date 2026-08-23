"""ref_real_attention.py - PyTorch REAL GQA attention reference for any layer + position.
CRITICAL FIX: For L1+, input must come from the PREVIOUS layer's OUTPUT, not the embedding.
This script now chains through layers 0..LAY-1 before computing attention for layer LAY.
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

LAY = int(sys.argv[1]) if len(sys.argv) > 1 else 0
POS = int(sys.argv[2]) if len(sys.argv) > 2 else 0
IMPL = sys.argv[3] if len(sys.argv) > 3 else "direct"  # direct or chain

p = f"model.layers.{LAY}."
toks = np.fromfile(f"{OUT}/01_tokens.bin", dtype=np.float32).astype(np.int64)
tok_this = int(toks[POS])
print(f"L{LAY} pos{POS} tok={tok_this} impl={IMPL}")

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

def forward_one_layer(layer_idx, x, pos, cache_k=None, cache_v=None, past_len=0):
    """Run one Qwen3 layer on input x at position pos.
    K/V cache is per-layer. Returns (output_x, cache_k, cache_v).
    cache_k/v have shape [past_len+1, HD] after this call (one more position added).
    """
    p = f"model.layers.{layer_idx}."
    n1 = L(p + "input_layernorm.weight")
    ln1 = rms(x, n1).astype(np.float32)
    
    Wq = L(p + "self_attn.q_proj.weight")
    Wk = L(p + "self_attn.k_proj.weight")
    Wv = L(p + "self_attn.v_proj.weight")
    Wo = L(p + "self_attn.o_proj.weight")
    q_norm_w = L(p + "self_attn.q_norm.weight")
    k_norm_w = L(p + "self_attn.k_norm.weight")
    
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
    
    # Per-layer cache for GQA: shape [n_kv_heads, past_len+1, head_dim]
    # Each KV head has its own cache of [past_len+1, head_dim] vectors.
    if cache_k is not None:
        assert cache_k.shape == (KVH, pos, HD), f"cache_k shape {cache_k.shape}, expected ({KVH},{pos},{HD})"
        cache_k = np.concatenate([cache_k, k[None, ...]], axis=1)  # append along time axis
        cache_v = np.concatenate([cache_v, v[None, ...]], axis=1)
    else:
        assert pos == 0, f"Expected pos=0 for first call, got pos={pos}"
        cache_k = k[None, ...].transpose(1, 0, 2)  # [KVH, 1, HD]
        cache_v = v[None, ...].transpose(1, 0, 2)
    assert cache_k.shape == (KVH, pos + 1, HD), f"cache_k shape {cache_k.shape}, expected ({KVH},{pos+1},{HD})"
    
    # REAL softmax attention over all cached positions (per KV head)
    scale = 1.0 / np.sqrt(HD)
    attn_out = np.zeros((QH, HD), dtype=np.float32)
    for hh in range(QH):
        kvh = hh // g
        kvec = cache_k[kvh]  # [KVH, pos+1, HD] -> [pos+1, HD]
        scores = np.array([np.dot(q[hh], kvec[p]) * scale for p in range(pos + 1)])
        max_s = scores.max()
        exp_s = np.exp(scores - max_s)
        weights = exp_s / exp_s.sum()
        for p in range(pos + 1):
            attn_out[hh] += weights[p] * cache_v[kvh, p]
    
    # Wo projection
    attn_out_flat = attn_out.reshape(QH * HD)
    x_attn = Wo @ attn_out_flat  # [H]
    
    # FFN (SwiGLU)
    n2 = L(p + "post_attention_layernorm.weight")
    ln2 = rms(x_attn, n2).astype(np.float32)
    
    W1 = L(p + "mlp.gate_proj.weight")  # [FFN, H]
    W3 = L(p + "mlp.up_proj.weight")    # [FFN, H]
    W2 = L(p + "mlp.down_proj.weight")  # [H, FFN]
    
    ffn_in = W1 @ ln2
    ffn2 = W3 @ ln2
    gate_up = ffn_in * (ffn2 / (1.0 + np.exp(-ffn2)))
    ffn_out = W2 @ gate_up
    
    x_out = x_attn + ffn_out  # residual
    return x_out, cache_k, cache_v

# ---- CHAINED: run layers 0..LAY-1 first ----
if IMPL == "chain":
    tok_this = int(toks[0])  # start from position 0's token
    emb = L("model.embed_tokens.weight")
    x = emb[tok_this].astype(np.float32).copy()
    del emb; import gc; gc.collect()
    
    cache_k = None
    cache_v = None
    for l in range(LAY):
        x, ck, cv = forward_one_layer(l, x, POS, None, None)
        print(f"  chained through L{l}, x rms={np.sqrt(np.mean(x**2)):.6f}")
    
    # Now run attention-only for LAY at pos=POS
    p = f"model.layers.{LAY}."
    n1 = L(p + "input_layernorm.weight")
    ln1 = rms(x, n1).astype(np.float32)
    ln1.astype('<f4').tofile(f"{SAVE}/ref_L{LAY}_pos{POS}_ln1_chain.bin")
    
    Wq = L(p + "self_attn.q_proj.weight")
    Wk = L(p + "self_attn.k_proj.weight")
    Wv = L(p + "self_attn.v_proj.weight")
    q_norm_w = L(p + "self_attn.q_norm.weight")
    k_norm_w = L(p + "self_attn.k_norm.weight")
    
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
    new_cache_k = np.concatenate([cache_k, k[None, ...]], axis=0)
    new_cache_v = np.concatenate([cache_v, v[None, ...]], axis=0)
    
    # Real attention
    scale = 1.0 / np.sqrt(HD)
    attn_out = np.zeros((QH, HD), dtype=np.float32)
    for hh in range(QH):
        kvh = hh // g
        kvec = new_cache_k[kvh]
        scores = np.array([np.dot(q[hh], kvec[p]) * scale for p in range(len(new_cache_k))])
        max_s = scores.max()
        exp_s = np.exp(scores - max_s)
        weights = exp_s / exp_s.sum()
        for p in range(len(new_cache_k)):
            attn_out[hh] += weights[p] * new_cache_v[kvh, p]
    
    attn_out.reshape(QH*HD).astype('<f4').tofile(f"{SAVE}/ref_L{LAY}_pos{POS}_attn_chain.bin")
    
    # Compare with C dumps
    c = np.fromfile(f"C:/Users/eman5/WuBuMM/build/dbg_L{LAY}_pos{POS}_attn.bin", dtype=np.float32)
    if len(c) == QH*HD:
        cos_c_real = np.dot(c, attn_out.reshape(QH*HD)) / (np.linalg.norm(c) * np.linalg.norm(attn_out.reshape(QH*HD)))
        cos_c_stub = np.dot(c, np.fromfile(f"{OUT}/ref_stages_mt/ref_L{LAY}_pos{POS}_attn.bin", dtype=np.float32)) / \
                     (np.linalg.norm(c) * np.linalg.norm(np.fromfile(f"{OUT}/ref_stages_mt/ref_L{LAY}_pos{POS}_attn.bin", dtype=np.float32)))
        print(f"\n=== L{LAY} pos{POS} attention (CHAINED input) ===")
        print(f"C attn[0:3]      = {c[:3]}")
        print(f"Chain attn[0:3]  = {attn_out.reshape(QH*HD)[:3]}")
        print(f"HF stub attn[0:3] = {np.fromfile(f'{OUT}/ref_stages_mt/ref_L{LAY}_pos{POS}_attn.bin', dtype=np.float32)[:3]}")
        print(f"Cos C vs Chain:  {cos_c_real:.6f}")
        print(f"Cos C vs Stub:   {cos_c_stub:.6f}")

# ---- DIRECT: use embedding only (for L0) ----
elif IMPL == "direct":
    emb = L("model.embed_tokens.weight")
    x = emb[tok_this].astype(np.float32).copy()
    del emb; import gc; gc.collect()
    
    # Same as before — single-step attention
    n1 = L(p + "input_layernorm.weight")
    ln1 = rms(x, n1).astype(np.float32)
    ln1.astype('<f4').tofile(f"{SAVE}/ref_L{LAY}_pos{POS}_ln1_direct.bin")
    
    Wq = L(p + "self_attn.q_proj.weight")
    Wk = L(p + "self_attn.k_proj.weight")
    Wv = L(p + "self_attn.v_proj.weight")
    q_norm_w = L(p + "self_attn.q_norm.weight")
    k_norm_w = L(p + "self_attn.k_norm.weight")
    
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
    
    q.astype('<f4').tofile(f"{SAVE}/ref_L{LAY}_pos{POS}_q_post_qknorm_rope.bin")
    k.astype('<f4').tofile(f"{SAVE}/ref_L{LAY}_pos{POS}_k_post_qknorm_rope.bin")
    v.astype('<f4').tofile(f"{SAVE}/ref_L{LAY}_pos{POS}_v.bin")
    
    # Real attention (single position)
    attn_out = np.zeros((QH, HD), dtype=np.float32)
    for hh in range(QH):
        attn_out[hh] = v[hh // g]
    attn_out.reshape(QH*HD).astype('<f4').tofile(f"{SAVE}/ref_L{LAY}_pos{POS}_attn_direct.bin")
    
    c = np.fromfile(f"C:/Users/eman5/WuBuMM/build/dbg_L{LAY}_pos{POS}_attn.bin", dtype=np.float32)
    if len(c) == QH*HD:
        cos_c_real = np.dot(c, attn_out.reshape(QH*HD)) / (np.linalg.norm(c) * np.linalg.norm(attn_out.reshape(QH*HD)))
        print(f"\n=== L{LAY} pos{POS} attention (DIRECT) ===")
        print(f"Cos C vs Real: {cos_c_real:.6f}")
