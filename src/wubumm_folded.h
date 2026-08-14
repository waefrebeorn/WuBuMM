/*
 * wubumm_folded.h — AVX2 folded sin/cos/exp for WuBuMM.
 *
 * The Folded Polynomial technique (KazeN64 / Silas Lock, from WuBuRVC
 * knowledge/FOLDED_POLYNOMIAL.md):
 *   Use symmetry to shrink the polynomial domain, then a LOWER-order
 *   polynomial beats a higher-order one on accuracy for the same/fewer cycles.
 *
 * cos on [0, π/4] + even symmetry + sin(x)=cos(x−π/2) + quarter-rotation
 * bit-math covers [−π, π] with ONE tiny polynomial. cos = sqrt(1−sin²) keeps
 * the sin/cos pair EXACTLY normalized (sin²+cos²=1 is exact).
 *
 * This is the scalar hot path for: vocoder sine excitation, snake activation,
 * STFT windows, and diffusion schedulers (exp via 2^(x·log2e)).
 *
 * Scalar fallback provided (compile without -mavx2). Self-contained C11.
 */
#ifndef WUBUMM_FOLDED_H
#define WUBUMM_FOLDED_H

#ifdef __cplusplus
extern "C" {
#endif

/* Folded sin, x in radians (any range, reduced internally). AVX2+scalar. */
float wubumm_sin_folded(float x);

/* Folded cos, x in radians. */
float wubumm_cos_folded(float x);

/* Fast exp(x) via 2^(x·log2e) + bit-level range reduction. */
float wubumm_exp_folded(float x);

/* SiLU (swish): x·sigmoid(x), folded exp. Used everywhere in H3/Music3. */
float wubumm_silu_folded(float x);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_FOLDED_H */
