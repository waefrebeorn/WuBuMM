"""FAST reference: ONE Qwen3 block, 3-token PREFILL (multi-position GQA).
Mirrors c_llm_block1.c exactly. Tests the part the 1-token test skipped:
K/V caching across positions and causal attention to prior tokens.
Runs <1s, no model load. Pure numpy."""
import numpy as np

H, QH, KVH, HD, FFN = 64, 4, 2, 16, 128
SEQ, ROPE = 3, 1_000_000.0
rng = np.random.default_rng(12345)

def rnorm(shape): return rng.standard_normal(shape).astype(np.float32) * 0.05

Wq = rnorm((QH*HD, H)); Wk = rnorm((KVH*HD, H)); Wv = rnorm((KVH*HD, H))
Wo = rnorm((H, QH*HD)); W1 = rnorm((FFN, H)); W3 = rnorm((FFN, H)); W2 = rnorm((H, FFN))
n1 = (1 + rnorm(H)).astype(np.float32); n2 = (1 + rnorm(H)).astype(np.float32)
qn = (1 + rnorm(HD)).astype(np.float32); kn = (1 + rnorm(HD)).astype(np.float32)
X = [rnorm((H,)) for _ in range(SEQ)]

def rmsnorm(x, w, eps=1e-6):
    v = np.mean(x*x, axis=-1, keepdims=True)
    return (x / np.sqrt(v + eps)) * w

def rope(x, pos):  # x: [heads, HD]
    half = HD//2
    freqs = 1.0 / (ROPE ** (np.arange(half, dtype=np.float32) * 2.0 / HD))
    ang = pos * freqs; c = np.cos(ang); s = np.sin(ang)
    x1 = x[..., :half]; x2 = x[..., half:]
    out = np.empty_like(x)
    out[..., :half] = x1*c - x2*s
    out[..., half:] = x2*c + x1*s
    return out

# KV cache [SEQ, KVH, HD]
Kcache = np.zeros((SEQ, KVH, HD), dtype=np.float32)
Vcache = np.zeros((SEQ, KVH, HD), dtype=np.float32)
g = QH // KVH

def block(x, pos):
    x = x.copy(); res = x.copy()
    h = rmsnorm(x, n1)
    q = (h @ Wq.T).reshape(QH, HD); k = (h @ Wk.T).reshape(KVH, HD); v = (h @ Wv.T).reshape(KVH, HD)
    q = rmsnorm(q, qn); k = rmsnorm(k, kn)
    q = rope(q, pos); k = rope(k, pos)
    Kcache[pos] = k; Vcache[pos] = v
    out = np.empty((QH, HD), dtype=np.float32)
    for hh in range(QH):
        kvh = hh // g; qh = q[hh]
        scores = (Kcache[:pos+1, kvh, :] @ qh) / np.sqrt(HD)  # [pos+1]
        w = np.exp(scores - scores.max()); w /= w.sum()
        out[hh] = w @ Vcache[:pos+1, kvh, :]
    attn = out.reshape(QH*HD)
    x = res + attn @ Wo.T
    res = x.copy(); h = rmsnorm(x, n2)
    gate = h @ W1.T; up = h @ W3.T
    x = res + (gate * (up / (1 + np.exp(-up)))) @ W2.T
    return x.astype(np.float32)

Y = X[0].copy()
for t in range(SEQ):
    Y = block(Y if t > 0 else X[0], t)
# re-run cleanly: each token is independent input to the block (prefill)
Y = None
for t in range(SEQ):
    Y = block(X[t], t)
Y.tofile("build/ref_block1.bin")
for nm, arr in [("w_Wq",Wq),("w_Wk",Wk),("w_Wv",Wv),("w_Wo",Wo),
                ("w_W1",W1),("w_W3",W3),("w_W2",W2),("w_n1",n1),
                ("w_n2",n2),("w_qn",qn),("w_kn",kn)]:
    arr.astype(np.float32).tofile("build/"+nm+".bin")
# also dump all 3 input tokens
np.stack(X).astype(np.float32).tofile("build/w_Xall.bin")
print("ref_block1 (3-token prefill) wrote", Y.shape, "norm", float(np.linalg.norm(Y)))
