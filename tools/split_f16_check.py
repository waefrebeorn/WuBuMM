#!/usr/bin/env python3
"""split_f16_check.py — can two f16 registers carry enough precision to replace the f32 GEMM?

The engine's qkv/out_proj GEMMs run at 2.96 TFLOPS on the f32 tiled shader, while the f16
cooperative-matrix path measures 5.6 TFLOPS on the same card (and fp16 tensor cores are rated
34-41 TFLOPS with f32 accumulate). Converting those GEMMs to plain f16 is a precision change that
would lose ~13 mantissa bits. The alternative is to keep TWO f16 values per number:

    x = x_hi + x_lo * 2^-11      (x_hi = f16(x), x_lo = f16((x - x_hi) * 2^11))

so A@B ≈ Ahi@Bhi + (Ahi@Blo + Alo@Bhi) * 2^-11, i.e. three f16 GEMMs with f32 accumulation,
dropping the lo·lo term. Prior art: SGEMM-cube (arXiv 2507.23387), Ozaki-scheme tensor-core GEMM,
cuMpSGEMM. Reported accuracy for the 3-term scheme is ~22 bits.

Two things the papers warn about, both reproduced here:
  * two f16 CANNOT hold a f32 mantissa exactly - bits are lost, so this is precision-equivalent,
    not exact;
  * the residual must be scaled explicitly or it under-runs the f16 exponent range.

What this checks: cosine and relative error against the f32 reference, at the engine's real qkv
shape (M=860, N=7168, K=5376) and at several weight magnitudes, for plain-f16 vs 3-term vs 4-term.

CPU only, numpy, no device.
"""
import numpy as np


def split(x):
    """f32 -> (hi, lo) f16 pair, with lo scaled back up by 2^11 so it stays in f16 range."""
    hi = x.astype(np.float16)
    resid = x - hi.astype(np.float32)
    lo = (resid * 2048.0).astype(np.float16)   # 2^11
    return hi, lo


def gemm_terms(a_f32, b_f32, terms):
    """Emulate tensor-core GEMM: f16 inputs, f32 accumulation (exact for f16*f16 products)."""
    ah, al = split(a_f32)
    bh, bl = split(b_f32)
    ah32, al32 = ah.astype(np.float32), al.astype(np.float32)
    bh32, bl32 = bh.astype(np.float32), bl.astype(np.float32)
    if terms == 1:
        return ah32 @ bh32.T
    out = ah32 @ bh32.T
    out += (ah32 @ bl32.T) / 2048.0
    out += (al32 @ bh32.T) / 2048.0
    if terms == 4:
        out += (al32 @ bl32.T) / (2048.0 * 2048.0)
    return out


def measure(name, M, N, K, scale, seed=7):
    rng = np.random.default_rng(seed)
    a = (rng.standard_normal((M, K)) * scale).astype(np.float32)
    b = (rng.standard_normal((N, K)) * scale).astype(np.float32)
    ref = a @ b.T

    print(f"\n{name}  M={M} N={N} K={K} scale={scale}")
    print(f"  {'scheme':>10} {'cosine':>16} {'max rel err':>13} {'rms rel err':>13}  gate(>=0.999)")
    for terms, label in ((1, "f16 x1"), (3, "f16 x3"), (4, "f16 x4")):
        got = gemm_terms(a, b, terms)
        denom = np.linalg.norm(ref) * np.linalg.norm(got)
        cos = float((ref.ravel() @ got.ravel()) / denom) if denom else 0.0
        scale_ref = np.abs(ref).max()
        rel = float(np.abs(ref - got).max() / scale_ref) if scale_ref else 0.0
        rms = float(np.sqrt(((ref - got) ** 2).mean()) / (np.sqrt((ref ** 2).mean()) or 1.0))
        verdict = "PASS" if cos >= 0.999 else "FAIL"
        print(f"  {label:>10} {cos:>16.12f} {rel:>13.3e} {rms:>13.3e}  {verdict}")

    # what plain f16 does to the INPUTS alone (no GEMM), which is the precision actually lost
    a16 = a.astype(np.float16).astype(np.float32)
    inp_rel = float(np.abs(a - a16).max() / np.abs(a).max())
    ahi, alo = split(a)
    a2 = ahi.astype(np.float32) + alo.astype(np.float32) / 2048.0
    inp_rel2 = float(np.abs(a - a2).max() / np.abs(a).max())
    print(f"  input representation: plain f16 rel err {inp_rel:.3e} | hi+lo/2^11 rel err {inp_rel2:.3e}")


if __name__ == "__main__":
    # K = 5376 is the engine's real inner dimension and is what governs accumulation error;
    # M and N are reduced so numpy can finish. Precision is a per-element property, so the
    # scaling behaviour with K is what transfers, not the matrix size.
    measure("qkv  real K, small M/N", 32, 256, 5376, 0.02)
    measure("qkv  real K, larger acts", 32, 256, 5376, 1.0)
    measure("ffn  real K", 32, 256, 5376, 0.05)
    # small sanity shapes so a shape bug cannot hide
    measure("tiny", 4, 8, 16, 0.5)
