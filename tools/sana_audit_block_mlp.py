"""Adjudicate the C11 vs PyTorch block-MLP mismatch with a float64 recomputation.

Both implementations are fp32: the reference runs torch's fp32 BLAS, the C11 gate uses a double
accumulator. When they disagree we must not guess which is right -- recompute the same math in
float64 from the exported inputs and weights, then measure each candidate's distance to that truth.
Whoever is closer to float64 is the accurate implementation; the other carries the rounding error.
"""
import json
import os

import numpy as np

D = r"D:/AI/models/sana_video2/ref_activations/block00"
C11_DELTA = os.path.join(D, "delta_c11.f32")

meta = json.load(open(os.path.join(D, "meta.json")))
C = meta["channels"]
FF = meta["hidden_ff"]
T = meta["tokens"]
eps = meta["layernorm_eps"]


def load(name, shape=None):
    a = np.fromfile(os.path.join(D, name + ".f32"), dtype="<f4").astype(np.float64)
    return a.reshape(shape) if shape else a


hidden = load("hidden", (T, C))
t0 = load("t0", (6, C))
ss = load("ss_table", (6, C))
wg = load("w_gate", (FF, C))
bg = load("b_gate")
wu = load("w_up", (FF, C))
bu = load("b_up")
wd = load("w_down", (C, FF))
bd = load("b_down")

ref_normed = load("normed", (T, C))
ref_in = load("mlp_input", (T, C))
ref_out = load("mlp_out", (T, C))
ref_delta = load("delta_ref", (T, C))
c11_delta = np.fromfile(C11_DELTA, dtype="<f4").astype(np.float64).reshape(T, C)

mod = ss + t0
shift, scale, gate = mod[3], mod[4], mod[5]

# float64 truth
mean = hidden.mean(axis=1, keepdims=True)
var = hidden.var(axis=1, keepdims=True)
normed = (hidden - mean) / np.sqrt(var + eps)
mlp_in = normed * (1.0 + scale) + shift
g = mlp_in @ wg.T + bg
u = mlp_in @ wu.T + bu
act = (g / (1.0 + np.exp(-g))) * u
out64 = act @ wd.T + bd
delta64 = gate * out64


def dist(a, b):
    d = a - b
    return float(np.sqrt((d * d).sum())), float(np.abs(d).max())


for label, cand in (("torch fp32 ref", ref_delta), ("C11 double-acc", c11_delta)):
    l2, mx = dist(cand, delta64)
    rel = l2 / float(np.sqrt((delta64 * delta64).sum()))
    print(f"{label:16s} vs float64 truth: L2={l2:.6e} max_abs={mx:.3e} rel_L2={rel:.3e}")

# Same adjudication for the intermediate stages the reference provides.
for label, ref_stage, truth in (("normed", ref_normed, normed),
                                ("mlp_input", ref_in, mlp_in),
                                ("mlp_out", ref_out, out64)):
    l2, mx = dist(ref_stage, truth)
    rel = l2 / float(np.sqrt((truth * truth).sum()))
    print(f"torch {label:10s} vs float64: rel_L2={rel:.3e} max_abs={mx:.3e}")

# C11 must also agree with the reimplementation of our own formula (catches a C coding bug).
l2, mx = dist(c11_delta, delta64)
rel = l2 / float(np.sqrt((delta64 * delta64).sum()))
print()
print(f"C11 rel_L2 vs float64 = {rel:.3e}")
print("VERDICT:", "C11 matches float64 truth" if rel < 1e-6 else "C11 deviates from truth -> real bug")
