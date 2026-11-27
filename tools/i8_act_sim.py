#!/usr/bin/env python3
"""i8_act_sim.py — quantify the ACTIVATION half of W8A8 before any GPU run.

SIMULATION, clearly labelled as such: real block activations only exist at runtime, so this
uses heavy-tailed synthetic activations calibrated to the published description of video
DiT activations (extreme kurtosis, rare outliers far above the std). Its job is not to
predict the final latent cosine, but to answer one question that does not need real data:

    per-token DYNAMIC quantisation vs per-TENSOR quantisation  -- how much does the choice
    in quant_act_i8.comp actually buy?

The literature says per-tensor INT8 collapses on outliers while per-token holds. If this
reproduces that gap on plausible distributions, the kernel's design is justified; if not,
the design is over-engineered and should be per-tensor (cheaper, one scale for the matrix).

Usage: python tools/i8_act_sim.py [M] [K] [trials]
"""
import sys

import numpy as np


def q_per_token(A):
    amax = np.abs(A).max(axis=1, keepdims=True)
    s = np.where(amax > 0, amax / 127.0, 1.0)
    q = np.clip(np.rint(A / s), -127, 127)
    return q * s, s


def q_per_tensor(A):
    amax = float(np.abs(A).max())
    s = amax / 127.0 if amax > 0 else 1.0
    q = np.clip(np.rint(A / s), -127, 127)
    return q * s, s


def cos(a, b):
    af, bf = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(af @ bf / (np.linalg.norm(af) * np.linalg.norm(bf)))


def make_heavy_tail(M, K, rng, outlier_frac=0.002, out_scale=40.0):
    """Gaussian body plus sparse channel-level outliers, the shape the papers describe."""
    A = rng.standard_normal((M, K)).astype(np.float32)
    mask = rng.random((M, K)) < outlier_frac
    A[mask] *= out_scale
    return A


def smooth_quant(A, W, alpha=0.5):
    """SmoothQuant: migrate activation outliers into the weights before quantising.

    s_j = max|A_j|^alpha / max|W_j|^(1-alpha) per INPUT channel j; A/s and W*s are
    mathematically equivalent to A@W, but the outliers are now spread across both.
    This is the step the papers say is required, not optional.
    """
    sa = np.abs(A).max(axis=0)                      # (K,) per input channel
    sw = np.abs(W).max(axis=1)                      # (K,) per input channel: max over outputs
    s = (sa ** alpha) / np.maximum(sw ** (1.0 - alpha), 1e-30)
    s = np.maximum(s, 1e-30)
    return A / s, W * s[:, None]


def main():
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 944
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 5376
    trials = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    rng = np.random.default_rng(1234)

    print(f"shape {M}x{K}, {trials} trials, per-channel int8 weights held fixed\n")
    print(f"{'trial':>5s} {'kurtosis':>10s} {'act cos(dyn)':>13s} {'act cos(tensor)':>16s} "
          f"{'gemm cos(dyn)':>14s} {'gemm cos(tensor)':>17s} {'gemm cos(smooth)':>17s}")
    print("-" * 100)
    for t in range(trials):
        A = make_heavy_tail(M, K, rng)
        W = (rng.standard_normal((K, 2048)) * 0.02).astype(np.float32)
        Wq = np.clip(np.rint(W / (np.abs(W).max(axis=0, keepdims=True) / 127.0)), -127, 127)
        Wdq = Wq * (np.abs(W).max(axis=0, keepdims=True) / 127.0)

        Ad, _ = q_per_token(A)
        At, _ = q_per_tensor(A)
        C = A @ Wdq
        Cd = Ad @ Wdq
        Ct = At @ Wdq

        # SmoothQuant path: smooth, quantise both sides, multiply back the scales.
        As, Ws = smooth_quant(A, Wdq, 0.5)
        Asq, sas = q_per_token(As)
        wmax = np.abs(Ws).max(axis=0, keepdims=True)
        ssw = np.where(wmax > 0, wmax / 127.0, 1.0)
        Wsq = np.clip(np.rint(Ws / ssw), -127, 127) * ssw
        Cs = Asq @ Wsq

        kurt = float(((A - A.mean()) ** 4).mean() / (A.var() ** 2 + 1e-30))
        print(f"{t:5d} {kurt:10.1f} {cos(A, Ad):13.6f} {cos(A, At):16.6f} "
              f"{cos(C, Cd):14.6f} {cos(C, Ct):17.6f} {cos(C, Cs):17.6f}")
    print("-" * 100)
    print("If gemm cos(dyn) >> gemm cos(tensor), per-token dynamic is justified and the")
    print("kernel in quant_act_i8.comp should stay as written. If cos(smooth) > 0.999 where")
    print("the others are below it, SmoothQuant is mandatory and must be added to the recipe.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
