#!/usr/bin/env python3
"""i8_alpha_sweep.py — does any SmoothQuant alpha reach the cos >= 0.999 gate?

SIMULATION on heavy-tailed synthetic activations (see i8_act_sim.py for the caveat).
Sweeps alpha and reports the GEMM cosine for each, so the recipe is chosen on evidence
rather than by copying a paper's alpha=0.5.
"""
import sys
import numpy as np
sys.path.insert(0, "tools")
from i8_act_sim import make_heavy_tail, q_per_token, cos


def run(alpha, A, W, Wdq):
    if alpha is None:
        Ad, _ = q_per_token(A)
        return cos(A @ Wdq, Ad @ Wdq)
    sa = np.abs(A).max(axis=0)
    sw = np.abs(Wdq).max(axis=1)
    s = np.maximum((sa ** alpha) / np.maximum(sw ** (1.0 - alpha), 1e-30), 1e-30)
    As, Ws = A / s, Wdq * s[:, None]
    Asq, _ = q_per_token(As)
    wmax = np.abs(Ws).max(axis=0, keepdims=True)
    ssw = np.where(wmax > 0, wmax / 127.0, 1.0)
    Wsq = np.clip(np.rint(Ws / ssw), -127, 127) * ssw
    return cos(A @ Wdq, Asq @ Wsq)


def main():
    rng = np.random.default_rng(1234)
    M, K = 944, 5376
    print(f"shape {M}x{K}, kurtosis ~900 heavy tails, per-channel int8 weights\n")
    print(f"{'alpha':>8s} {'gemm cos':>12s}  {'gate 0.999':>12s}")
    print("-" * 38)
    for t in range(2):
        A = make_heavy_tail(M, K, rng)
        W = (rng.standard_normal((K, 2048)) * 0.02).astype(np.float32)
        wmax = np.abs(W).max(axis=0, keepdims=True)
        ssw = np.where(wmax > 0, wmax / 127.0, 1.0)
        Wdq = np.clip(np.rint(W / ssw), -127, 127) * ssw
        if t == 0:
            for alpha in [None, 0.0, 0.25, 0.5, 0.6, 0.75, 0.9]:
                c = run(alpha, A, W, Wdq)
                label = "none" if alpha is None else f"{alpha:.2f}"
                print(f"{label:>8s} {c:12.6f}  {'PASS' if c >= 0.999 else 'fail':>12s}")
        else:
            best = max([(run(a, A, W, Wdq), a) for a in [None, 0.0, 0.25, 0.5, 0.6, 0.75, 0.9]])
            print(f"  trial 2 best: alpha={best[1]} cos={best[0]:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
