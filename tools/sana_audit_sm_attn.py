"""Float64 adjudicator for the softmax-attention gate.

A gate tripped at rel_L2 ~1.1e-6 while cos was 1.000000000. The doctrine is explicit: do not touch the
threshold, find out who is wrong. This recomputes the whole unit in float64 straight from the fp32
weights and inputs, then measures BOTH implementations against that truth:

  * reference (torch fp32, softmax in fp32)
  * C11 (scores in fp32, softmax and accumulation in double)

Whichever sits further from float64 truth is the one with the error.
"""
import sys

import numpy as np

D = r"D:/AI/models/sana_video2/ref_activations/block03_softmax"


def f32(name):
    return np.fromfile(f"{D}/{name}.f32", dtype="<f4")


def f64(name):
    return np.fromfile(f"{D}/{name}.f64", dtype="<f8")


def rel(a, b):
    return float(np.linalg.norm(a.astype(np.float64) - b.astype(np.float64)) / np.linalg.norm(b.astype(np.float64)))


def maxabs(a, b):
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


xin = f32("attn_in")
wqkv, wqn, wkn = f32("w_qkv"), f32("w_qnorm"), f32("w_knorm")
wog, bog, wproj, bproj = f32("w_outgate"), f32("b_outgate"), f32("w_proj"), f32("b_proj")
probs_ref, out_ref = f32("probs"), f32("out_ref")

C = bproj.size
T = xin.size // C
H = probs_ref.size // (T * T)
Dhd = C // H
R = Dhd // 2
rope = f64("rope").reshape(T, R, 2)

# ---- float64 truth ----
x64 = xin.astype(np.float64).reshape(T, C)
W = wqkv.astype(np.float64).reshape(3 * C, C)
qkv = x64 @ W.T                                    # (T, 3C), no bias


def rms(t, w, eps=1e-5):
    """RMSNorm over the last axis with a per-channel weight -- applied on (T, C) before head split,
    which is what the module does (the weight is C-wide, not head_dim-wide)."""
    return t / np.sqrt((t * t).mean(-1, keepdims=True) + eps) * w.astype(np.float64)


q = rms(qkv[:, :C], wqn).reshape(T, H, Dhd)
k = rms(qkv[:, C:2 * C], wkn).reshape(T, H, Dhd)
v = qkv[:, 2 * C:].reshape(T, H, Dhd)


def apply_rope(t):
    ph = rope                                       # (T, R, 2), broadcast over heads
    out = np.empty_like(t)
    for j in range(R):
        a = t[:, :, 2 * j]
        b = t[:, :, 2 * j + 1]
        out[:, :, 2 * j] = a * ph[:, j, 0][:, None] - b * ph[:, j, 1][:, None]
        out[:, :, 2 * j + 1] = a * ph[:, j, 1][:, None] + b * ph[:, j, 0][:, None]
    return out


q, k = apply_rope(q), apply_rope(k)
scores = np.einsum("thd,shd->hts", q, k) / np.sqrt(Dhd)
scores -= scores.max(-1, keepdims=True)
e = np.exp(scores)
probs_true = e / e.sum(-1, keepdims=True)
ctx = np.einsum("hts,shd->thd", probs_true, v).reshape(T, C)
gate = 1.0 / (1.0 + np.exp(-(x64 @ wog.astype(np.float64).reshape(C, C).T + bog.astype(np.float64))))
true_out = (ctx * gate) @ wproj.astype(np.float64).reshape(C, C).T + bproj.astype(np.float64)

c11_out = f32("out_c11") if "--c11" in sys.argv else None
c11_probs = f32("probs_c11") if "--c11" in sys.argv else None

pt = probs_true.reshape(-1)
to = true_out.reshape(-1)

print("== probs (H,T,T) ==")
print(f"  reference fp32 vs float64 truth : rel_L2 {rel(probs_ref, pt):.3e}  max_abs {maxabs(probs_ref, pt):.3e}")
if c11_probs is not None:
    print(f"  C11 double     vs float64 truth : rel_L2 {rel(c11_probs, pt):.3e}  max_abs {maxabs(c11_probs, pt):.3e}")
    print(f"  C11 vs reference                : rel_L2 {rel(c11_probs, probs_ref):.3e}")

print("== out (T,C) ==")
print(f"  reference fp32 vs float64 truth : rel_L2 {rel(out_ref, to):.3e}  max_abs {maxabs(out_ref, to):.3e}")
if c11_out is not None:
    print(f"  C11 double     vs float64 truth : rel_L2 {rel(c11_out, to):.3e}  max_abs {maxabs(c11_out, to):.3e}")
    print(f"  C11 vs reference                : rel_L2 {rel(c11_out, out_ref):.3e}")

if "--dump" in sys.argv:
    # Export the float64 oracle so the C11 gate can compare against something at least as accurate
    # as itself. Gating a double-precision port against an fp32 reference measures the reference's
    # own rounding error, which is exactly what tripped this gate at 1.1e-6.
    pt.astype("<f8").tofile(f"{D}/probs_true.f64")
    to.astype("<f8").tofile(f"{D}/out_true.f64")
    ctx.reshape(-1).astype("<f8").tofile(f"{D}/ctx_true.f64")
    (ctx * gate).reshape(-1).astype("<f8").tofile(f"{D}/gated_true.f64")
    print(f"  dumped float64 oracle: probs_true.f64 ({pt.size}), out_true.f64 ({to.size})")
