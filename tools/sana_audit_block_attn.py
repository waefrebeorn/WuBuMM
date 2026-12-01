"""Float64 adjudication of the block-0 GatedLinearAttention parity.

Same doctrine as the MLP gate: when C11 and the torch reference differ, recompute the math in float64
and measure both against that truth. The port that is closer is the accurate one; the other carries
rounding. Attention here has a 128x128 state with no softmax denominator, so accumulation order shows
up as real absolute differences while remaining negligible relative to the signal.
"""
import json
import os

import numpy as np

D = r"D:/AI/models/sana_video2/ref_activations/block00_attn"
meta = json.load(open(os.path.join(D, "meta.json")))
C, T, H, DIM = meta["channels"], meta["tokens"], meta["heads"], meta["head_dim"]
eps, R = meta["rms_eps"], meta["head_dim"] // 2


def f32(name, shape=None):
    a = np.fromfile(os.path.join(D, name + ".f32"), dtype="<f4").astype(np.float64)
    return a.reshape(shape) if shape else a


inp = f32("attn_in", (T, C))
wqkv = f32("w_qkv", (3 * C, C))
wqn, wkn = f32("w_qnorm"), f32("w_knorm")
wbeta, bbeta = f32("w_beta", (H, C)), f32("b_beta")
wog, bog = f32("w_outgate", (C, C)), f32("b_outgate")
won = f32("w_onorm")
wproj, bproj = f32("w_proj", (C, C)), f32("b_proj")
rope = np.fromfile(os.path.join(D, "rope.f64"), dtype="<f8").reshape(T, R, 2)
rope = rope[..., 0] + 1j * rope[..., 1]                      # (T, R), broadcast over heads

ref_out = f32("out_ref", (T, C))
c11_out = np.fromfile(os.path.join(D, "out_c11.f32"), dtype="<f4").astype(np.float64).reshape(T, C)


def rms(x, w, axis):
    return x / np.sqrt((x * x).mean(axis=axis, keepdims=True) + eps) * w


qkv = inp @ wqkv.T
q, k, v = qkv[:, :C], qkv[:, C:2 * C], qkv[:, 2 * C:]

qn = rms(q, wqn, 1).reshape(T, H, DIM).transpose(1, 2, 0)     # (H, DIM, T)
kn = rms(k, wkn, 1).reshape(T, H, DIM).transpose(1, 2, 0)
vv = v.reshape(T, H, DIM).transpose(1, 2, 0)


def apply_rope(x):
    """Match _apply_rope_channel_first: complex pairs along dim, table broadcast over heads."""
    xr = x.reshape(H, DIM // 2, 2, T)                          # pairs (2j, 2j+1)
    z = xr[:, :, 0, :] + 1j * xr[:, :, 1, :]                   # (H, R, T)
    z = z * rope.T[None, :, :]                                 # (1, R, T) broadcast
    out = np.empty((H, DIM, T), dtype=np.complex128)
    out[:, 0::2, :] = z.real
    out[:, 1::2, :] = z.imag
    return out.real


qr, kr = apply_rope(qn), apply_rope(kn)
beta = (1.0 / (1.0 + np.exp(-(inp @ wbeta.T + bbeta)))).T[:, None, :]     # (H,1,T)
kg = kr * beta
kv = np.matmul(vv, kg.transpose(0, 2, 1))                     # (H, DIM, DIM)
pre = np.matmul(kv, qr)
post = rms(pre, won[None, :, None], 1)
flat = post.reshape(H, DIM, T).transpose(2, 0, 1).reshape(T, C)
gated = flat * (1.0 / (1.0 + np.exp(-(inp @ wog.T + bog))))
out64 = gated @ wproj.T + bproj


def dist(a, b):
    d = a - b
    return float(np.sqrt((d * d).sum())), float(np.abs(d).max())


den = float(np.sqrt((out64 * out64).sum()))
for label, cand in (("torch fp32 ref", ref_out), ("C11 double-acc", c11_out)):
    l2, mx = dist(cand, out64)
    print(f"{label:16s} vs float64 truth: rel_L2={l2 / den:.3e} max_abs={mx:.3e}")

l2, mx = dist(c11_out, out64)
print()
print(f"C11 rel_L2 vs float64 = {l2 / den:.3e}")
print("VERDICT:", "C11 matches float64 truth" if l2 / den < 1e-6 else "C11 deviates -> real bug")
