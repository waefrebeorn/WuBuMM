#!/usr/bin/env python3
"""
qwen3_ref_block.py — Faithful Python reference for one WuBuMM Qwen3 decoder block.
Mirrors src/wubumm_qwen3.c exactly:
  - RMSNorm eps=1e-6 (wubumm_rmsnorm)
  - RoPE per head: freq=1/base^(2i/dim), rotate (i, i+half)   [when has_qk_norm]
  - per-head q/k RMSNorm (q_norm/k_norm)                       [when has_qk_norm]
  - GQA decode: scale=1/sqrt(hd), softmax over cached pos 0..pos, weighted V
  - SwiGLU: ffn_in = (w1.x) * silu(w3.x);  x = residual + w2.ffn_in
Weights are deterministic synthetic (faithful shapes). Dumps identical bytes that
the C consumer (tools/qwen3_c_block.c) reads, so we cosine-compare C vs reference.
"""
import numpy as np, struct, os, math

OUT = "build/qwen3ref"
os.makedirs(OUT, exist_ok=True)

# Config (tiny but faithful; includes qk_norm + rope like real Qwen3)
H = 16          # hidden
QH = 4          # query heads
KVH = 2         # kv heads
HD = 8          # head dim
FF = 32         # ffn dim
MAXCTX = 8
BASE = 10000.0  # rope base (C default; Python uses same -> matches regardless)

rng = np.random.RandomState(1234)
def W(*shape): return (rng.randn(*shape).astype(np.float32) * 0.3 + 0.1).astype(np.float32)

wq = W(QH*HD, H)      # [qh*hd, H]  row-major (out=k, in=i)
wk = W(KVH*HD, H)     # [kvh*hd, H] row-major
wv = W(KVH*HD, H)
wo = W(H, QH*HD)      # [H, qh*hd]
w1 = W(FF, H)         # gate proj [ff, H]
w3 = W(FF, H)         # up proj   [ff, H]
w2 = W(H, FF)         # down proj [H, ff]
n1 = W(H); n2 = W(H)
qn = np.ones(QH*HD, np.float32)   # identity q-norm
kn = np.ones(KVH*HD, np.float32)  # identity k-norm
x0 = W(H)             # token at pos 0
x1 = W(H)             # token at pos 1

def dump(name, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    with open(os.path.join(OUT, name), "wb") as f:
        f.write(arr.tobytes())

dump("wq", wq); dump("wk", wk); dump("wv", wv); dump("wo", wo)
dump("w1", w1); dump("w3", w3); dump("w2", w2)
dump("n1", n1); dump("n2", n2); dump("qn", qn); dump("kn", kn)
dump("x0", x0); dump("x1", x1)

# ---------- reference forward (single token, builds KV cache over positions) ----------
def rmsnorm(x, w, eps=1e-6):
    ss = float(np.sum(x*x))
    inv = 1.0/math.sqrt(ss/len(x) + eps)
    return (x*inv*w).astype(np.float32)

def rope(v, pos, base):
    half = len(v)//2
    out = v.copy()
    for i in range(half):
        freq = 1.0/(base**(2.0*i/len(v)))
        ang = pos*freq
        c, s = math.cos(ang), math.sin(ang)
        x0v, x1v = v[i], v[i+half]
        out[i]      = x0v*c - x1v*s
        out[i+half] = x0v*s + x1v*c
    return out.astype(np.float32)

def block(x, pos, kcache, vcache):
    """x: [H] token at this pos. kcache/vcache: [KVH, MAXCTX, HD] (pre-allocated)."""
    res = x.copy()
    xn = rmsnorm(x, n1)
    # Q
    q = (wq @ xn).astype(np.float32)            # [QH*HD]
    # K, V per kv head
    for h in range(KVH):
        ki = (wk[h*HD:(h+1)*HD] @ xn).astype(np.float32)   # [HD]
        vi = (wv[h*HD:(h+1)*HD] @ xn).astype(np.float32)
        ki = rmsnorm(ki, kn[h*HD:(h+1)*HD])
        ki = rope(ki, pos, BASE)
        kcache[h, pos] = ki
        vcache[h, pos] = vi
    # q norm + rope
    qfull = q.reshape(QH, HD)
    for h in range(QH):
        qh = rmsnorm(qfull[h], qn[h*HD:(h+1)*HD])
        qh = rope(qh, pos, BASE)
        qfull[h] = qh
    q = qfull.reshape(-1)
    # GQA decode
    attn_out = np.zeros(QH*HD, np.float32)
    scale = 1.0/math.sqrt(HD)
    heads_per_kv = QH//KVH
    for h in range(QH):
        kvh = h//heads_per_kv
        qh = q[h*HD:(h+1)*HD]
        scores = np.array([float(np.dot(qh, kcache[kvh, p]))*scale for p in range(pos+1)])
        scores -= scores.max()
        e = np.exp(scores); e /= e.sum()
        o = np.zeros(HD, np.float32)
        for p in range(pos+1):
            o += e[p]*vcache[kvh, p]
        attn_out[h*HD:(h+1)*HD] = o
    # out proj + residual
    x = res + wo @ attn_out
    # FFN
    res2 = x.copy()
    xn2 = rmsnorm(x, n2)
    gate = w1 @ xn2            # [FF]
    up   = w3 @ xn2            # [FF]
    act  = (gate * (up/(1.0+np.exp(-up)))).astype(np.float32)   # silu(up)*gate
    x = res2 + w2 @ act
    return x.astype(np.float32)

kcache = np.zeros((KVH, MAXCTX, HD), np.float32)
vcache = np.zeros((KVH, MAXCTX, HD), np.float32)
y0 = block(x0, 0, kcache, vcache)
y1 = block(x1, 1, kcache, vcache)
dump("y0", y0); dump("y1", y1)

print(f"ref: y0[:4]={y0[:4].tolist()}")
print(f"ref: y1[:4]={y1[:4].tolist()}")
print("Qwen3 reference block dumped ->", OUT)
