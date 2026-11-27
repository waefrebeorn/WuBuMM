#!/usr/bin/env python3
"""im2col_check.py — prove the im2col+GEMM formulation of the TAE conv BEFORE any shader exists.

The design note (docs/IMPLICIT_GEMM_TAE.md) claims a 3x3 conv is C[M,N] = A[M,K] @ B[K,N] with
M = output pixels, N = co, K = ci*9, B in the existing [tap][co] layout, and that K can be zero
padded up to a multiple of 16 without changing the result. Those are the claims a shader would
bake in, and a wrong tap order or padding convention produces a plausible-looking kernel that is
subtly wrong — the class of bug that costs a session (see L82).

So verify the algebra here first, on the CPU, with numpy. If this passes, the shader has a
known-correct target; if it fails, no GPU time was spent finding out.

    python tools/im2col_check.py

Exit code 0 = every shape and every padding case matched.
"""
import sys

import numpy as np

rng = np.random.default_rng(20261127)


def direct_conv(x, w, b=None):
    """Reference: NCHW 3x3 zero-padded conv, the exact semantics of the C11 oracle."""
    ci, h, wd = x.shape
    co = w.shape[0]
    out = np.zeros((co, h, wd), dtype=np.float64)
    if b is not None:
        out += b[:, None, None]
    for o in range(co):
        for i in range(ci):
            for ky in range(3):
                for kx in range(3):
                    # zero padding: source row y+ky-1
                    for y in range(h):
                        sy = y + ky - 1
                        if sy < 0 or sy >= h:
                            continue
                        for xx in range(wd):
                            sx = xx + kx - 1
                            if sx < 0 or sx >= wd:
                                continue
                            out[o, y, xx] += w[o, i, ky, kx] * x[i, sy, sx]
    return out


def to_gemm_form(x, w, kpad=0):
    """A[M,K] and B[K,N] with M = pixels, N = co, K = ci*9 (+ optional zero padding).

    tap index is (i*3 + ky)*3 + kx — the same order the C11 code packs `wp` in, and the same
    order the shaders index. Getting this wrong is the whole risk being tested.
    """
    ci, h, wd = x.shape
    co = w.shape[0]
    K = ci * 9
    M = h * wd

    A = np.zeros((M, K + kpad), dtype=np.float64)
    for i in range(ci):
        for ky in range(3):
            for kx in range(3):
                tap = (i * 3 + ky) * 3 + kx
                for y in range(h):
                    sy = y + ky - 1
                    if sy < 0 or sy >= h:
                        continue
                    for xx in range(wd):
                        sx = xx + kx - 1
                        if sx < 0 or sx >= wd:
                            continue
                        A[y * wd + xx, tap] = x[i, sy, sx]

    # B[tap][co] == the packed layout the kernels already use; rows padded with zeros
    B = np.zeros((K + kpad, co), dtype=np.float64)
    for i in range(ci):
        for ky in range(3):
            for kx in range(3):
                tap = (i * 3 + ky) * 3 + kx
                B[tap, :] = w[:, i, ky, kx]

    return A, B, (M, K)


def check(name, ci, co, h, wd, use_bias, kpad=0):
    x = rng.standard_normal((ci, h, wd))
    w = rng.standard_normal((co, ci, 3, 3)) * 0.2
    b = rng.standard_normal(co) * 0.1 if use_bias else None

    ref = direct_conv(x, w, b)
    A, B, (M, K) = to_gemm_form(x, w, kpad)
    got = (A @ B).T.reshape(co, h, wd)
    if b is not None:
        got += b[:, None, None]

    maxdiff = float(np.abs(got - ref).max())
    ok = maxdiff < 1e-10
    pad_txt = f" K={K}+{kpad}" if kpad else f" K={K}"
    print(f"  {'PASS' if ok else 'FAIL'}  {name:22s} N={co:3d}{pad_txt:12s} max|diff|={maxdiff:.3e}")
    return ok


def main():
    print("== im2col+GEMM vs direct conv (numpy, float64) ==")
    ok = True
    # the four shapes that fit 16x16x16 with no padding
    ok &= check("96->96", 96, 96, 6, 5, True)
    ok &= check("96->64", 96, 64, 6, 5, True)
    ok &= check("64->64", 64, 64, 5, 7, True)
    ok &= check("64->64 nobias", 64, 64, 4, 4, False)

    # shapes needing padding: module 1 has K=216, final has N=3
    print("\n== K padding to a multiple of 16 ==")
    ok &= check("24->96 K=216", 24, 96, 5, 5, True)
    ok &= check("24->96 K pad 8", 24, 96, 5, 5, True, kpad=8)
    # and confirm padding changes NOTHING, not merely that both match the reference
    x = rng.standard_normal((24, 5, 5))
    w = rng.standard_normal((96, 24, 3, 3)) * 0.2
    A0, B0, _ = to_gemm_form(x, w, 0)
    A1, B1, _ = to_gemm_form(x, w, 8)
    same = np.abs((A0 @ B0) - (A1 @ B1)).max() < 1e-12
    print(f"  {'PASS' if same else 'FAIL'}  K padding 216->224 is a no-op (max|diff| "
          f"{float(np.abs((A0 @ B0) - (A1 @ B1)).max()):.3e})")
    ok &= same

    print("\n== intensity check quoted in the design note ==")
    for ci, co in [(64, 64), (96, 96)]:
        macs = ci * co * 9
        traffic = (ci * 9 * 4 * 2) + (co * 4)   # write+read one patch row, write one output px
        print(f"  ci={ci} co={co}: {macs/traffic:5.2f} MAC/byte "
              f"(needs >~5 to be compute-bound at 4 TMAC/s vs 400 GB/s)")

    print(f"\n{'RESULT: PASS' if ok else 'RESULT: FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
