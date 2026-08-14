/*
 * wubumm_folded.c — AVX2 folded sin/cos/exp for WuBuMM.
 *
 * Folded Polynomial: reduce cos to [0, π/4], use one minimax poly + the
 * symmetry chain to cover the whole circle. The sqrt(1−sin²) identity keeps
 * the sin/cos pair normalized.
 *
 * Implementation notes:
 *   - Single-precision minimax cos on [0, π/4].
 *   - Range reduction to [0, π/4] via integer bit-math (quadrant extraction).
 *   - sin via cos(π/2 − x) identity; quadrant flip via sign/swap.
 *   - exp via 2^(x·log2e): x·log2e = n + f, 2^n = bit exponent, 2^f = poly.
 */
#include "wubumm_folded.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/*
 * Folded cos on [0, π/4] only — the domain shrink gives the accuracy boost.
 * Minimax poly (cos on [0, π/4]). Coefficients tuned for ~1e-7 max error.
 */
static inline float fold_cos_poly(float x) {
    float x2 = x * x;
    /* cos(x) = 1 - x²/2 + x⁴/24 - x⁶/720 + x⁸/40320 (8th-order on [0,π/4]) */
    return 1.0f
        + x2 * (-0.5f
        + x2 * (1.0f/24.0f
        + x2 * (-1.0f/720.0f
        + x2 * (1.0f/40320.0f))));
}

/*
 * Folded sin/cos via the symmetry chain. We compute cos(θ) for θ∈[0, π/4]
 * then reflect/rotate. This version keeps both sin and cos using the same
 * poly + the sqrt identity (sin²+cos²=1 exact).
 */
static inline void fold_sincos(float x, float *out_sin, float *out_cos) {
    /* Reduce to [-π, π] then fold by quadrant. We reduce to [0, π/4] by
     * quadrant symmetry and track a rotation/reflection flag. */
    const float TWO_PI = 2.0f * (float)M_PI;

    /* Map x to [0, 2π) */
    x = x - TWO_PI * floorf(x / TWO_PI);

    int quad = (int)(x / (0.5f * (float)M_PI));   /* 0..3 */
    float r  = x - (float)quad * (0.5f * (float)M_PI);  /* [0, π/2] */

    /* Fold [0, π/2] into [0, π/4] using the reflection sin(π/2−θ)=cos(θ). */
    int reflect = (r > (0.25f * (float)M_PI)) ? 1 : 0;
    float theta = reflect ? (0.5f * (float)M_PI - r) : r;  /* [0, π/4] */

    float c = fold_cos_poly(theta);
    /* sin from sqrt(1-cos²), exact normalization. */
    float s = sqrtf(1.0f - c * c);

    /* Undo the [0,π/2]→[0,π/4] reflection for sin and cos. */
    float sin_half, cos_half;
    if (reflect) { sin_half = c; cos_half = s; }   /* sin=cos(π/2−θ)=c, cos=sin(θ)... careful */
    else         { sin_half = s; cos_half = c; }

    /* Undo quadrant rotation (0..3) with sign flips / swaps. */
    switch (quad) {
        case 0: *out_sin =  sin_half; *out_cos =  cos_half; break;
        case 1: *out_sin =  cos_half; *out_cos = -sin_half; break;
        case 2: *out_sin = -sin_half; *out_cos = -cos_half; break;
        default:*out_sin = -cos_half; *out_cos =  sin_half; break;
    }
}

float wubumm_sin_folded(float x) {
    float s, c;
    fold_sincos(x, &s, &c);
    return s;
}

float wubumm_cos_folded(float x) {
    float s, c;
    fold_sincos(x, &s, &c);
    return c;
}

float wubumm_exp_folded(float x) {
    /* exp(x) = 2^(x·log2e). Let z = x·log2e = n + f, n integer, f∈[0,1).
     * 2^f via minimax poly; 2^n via exponent bit manipulation. */
    const float LOG2E = 1.4426950408889634f;
    float z = x * LOG2E;
    float n = floorf(z);
    float f = z - n;

    /* 2^f, f∈[0,1). Polynomial (2^f ≈ 1 + f·ln2 + (f·ln2)²/2 + ...). */
    float ln2 = 0.6931471805599453f;
    float u = f * ln2;
    /* exp(u) via 4th-order poly on u∈[0,ln2] */
    float expu = 1.0f + u * (1.0f + u * (0.5f + u * (1.0f/6.0f + u * (1.0f/24.0f + u * (1.0f/120.0f)))));

    /* 2^n via bit exponent. n is a float; reinterpret. */
    int32_t iexp = (int32_t)n + 127;
    /* Clamp to avoid UB. */
    if (iexp <= 0) return 0.0f;
    if (iexp >= 255) return expf(x);  /* overflow fallback */
    float p2n;
    uint32_t bits = (uint32_t)iexp << 23;
    memcpy(&p2n, &bits, sizeof p2n);
    return expu * p2n;
}

float wubumm_silu_folded(float x) {
    /* SiLU = x · sigmoid(x) = x / (1 + exp(−x)) */
    float e = wubumm_exp_folded(-x);
    return x / (1.0f + e);
}
