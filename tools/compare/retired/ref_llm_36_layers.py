"""ref_llm_36_layers.py — PyTorch ground-truth per-layer norms + L5/L6 stage dumps.
Mirrors C dbg_dump stage semantics (ln1, attn, postattn, ln2, out).
NOTE: C dbg_dump("gate") fires AFTER silu(gate)*up combine; this script dumps
gate = W1@x2 (pre-silu), so DO NOT compare the 'gate' stage. Use ln1/attn/postattn/ln2/out.
Prints per-layer post-block norm (matching C's "after L%d norm" = sqrt(sum x^2)).
"""
import json, os, numpy as np, torch
from safetensors.torch import safe_open
P = "D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model"
idx = json.load(open(P + "/model.safetensors.index.json"))
_sc = {}
def L(name):
    shard = P + "/" + idx["weight_map"][name]
    h = _sc.get(shard)
    if h is None:
        h = safe_open(shard, "pt", "cpu"); _sc[shard] = h
    return h.get_tensor(name).float().numpy()
H, QH, KVH, HD, FFN = 4096, 32, 8, 128, 12288
ROPE = 1_000_000.0
emb = L("model.embed_tokens.weight"); tok = 151644
x = emb[tok].astype(np.float32).copy()
def rms(x, w, eps=1e-6):
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w
def rope(v, pos):
    n = v.shape[1]; half = n // 2
    freqs = 1.0 / (ROPE ** (np.arange(half, dtype=np.float32) * 2.0 / n))
    ang = pos * freqs; c = np.cos(ang); s = np.sin(ang)
    o = np.empty_like(v); o[:, :half] = v[:, :half] * c - v[:, half:] * s
    o[:, half:] = v[:, half:] * c + v[:, :half] * s
    return o
def dump(l, stage, v):
    v = np.ascontiguousarray(v, dtype=np.float32)
    v.tofile("E:/WuBuMM/verify/ref_L%d_pos0_%s.bin" % (l, stage))
g = QH // KVH
os.makedirs("E:/WuBuMM/verify", exist_ok=True)
STAGE_LAYERS = (5, 6)
for l in range(36):
    p = "model.layers.%d." % l
    Wq = L(p + "self_attn.q_proj.weight"); Wk = L(p + "self_attn.k_proj.weight"); Wv = L(p + "self_attn.v_proj.weight")
    Wo = L(p + "self_attn.o_proj.weight"); W1 = L(p + "mlp.gate_proj.weight"); W3 = L(p + "mlp.up_proj.weight")
    W2 = L(p + "mlp.down_proj.weight"); n1 = L(p + "input_layernorm.weight"); n2 = L(p + "post_attention_layernorm.weight")
    qn = L(p + "self_attn.q_norm.weight"); kn = L(p + "self_attn.k_norm.weight")
    residual = x.copy()
    xi = rms(x, n1)
    if l in STAGE_LAYERS: dump(l, "ln1", xi)
    q = Wq @ xi; k = Wk @ xi; v = Wv @ xi
    q = q.reshape(QH, HD); k = k.reshape(KVH, HD); v = v.reshape(KVH, HD)
    q = rope(q, 0); k = rope(k, 0); q = rms(q, qn); k = rms(k, kn)
    ctx = np.repeat(k, g, axis=0)
    scores = (q * ctx).sum(-1) / (HD ** 0.5); a = np.exp(scores - scores.max()); a /= a.sum()
    ctxv = np.repeat(v, g, axis=0)
    attn = (a[:, None] * ctxv)
    ao = (Wo @ attn.reshape(-1)).astype(np.float32)
    if l in STAGE_LAYERS: dump(l, "attn", ao)
    xr = residual + ao
    if l in STAGE_LAYERS: dump(l, "postattn", xr)
    x2 = rms(xr, n2)
    if l in STAGE_LAYERS: dump(l, "ln2", x2)
    gate = W1 @ x2; up = W3 @ x2; act = gate * (1.0 / (1.0 + np.exp(-gate))); down = W2 @ (act * up)
    if l in STAGE_LAYERS: dump(l, "gate", gate)  # pre-silu; C's gate dump is POST-combine — mismatch, skip
    x = xr + down
    if l in STAGE_LAYERS: dump(l, "out", x)
    print("after L%d norm=%.4f" % (l, np.sqrt((x * x).sum())))
