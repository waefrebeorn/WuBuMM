/*
 * wubumm_rmsnorm.c — RMSNorm for WuBuMM.
 *
 * Self-contained C11. AVX2+FMA path guarded by __AVX2__ (-mavx2), scalar
 * fallback otherwise. Uses __m256 with 8-wide reduction; sum of squares
 * accumulated in AVX2 then horizontal-summed at the end (same as scalar
 * accumulation order within blocks, deterministic).
 */
#include "wubumm_rmsnorm.h"

#include <math.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif

void wubumm_rmsnorm(float *x, const float *w, long d, float eps)
{
    if (!x || d <= 0) return;

    /* mean of squares */
    float sum_sq = 0.0f;
    long i = 0;

#ifdef __AVX2__
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= d; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(xv, xv, acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    sum_sq = _mm_cvtss_f32(s);
    for (; i < d; i++) sum_sq += x[i] * x[i];  /* tail */
#else
    for (; i < d; i++) sum_sq += x[i] * x[i];
#endif

    float rms = sqrtf(sum_sq / (float)d + eps);
    float inv = 1.0f / rms;

    if (w) {
        i = 0;
#ifdef __AVX2__
        __m256 invv = _mm256_set1_ps(inv);
        for (; i + 8 <= d; i += 8) {
            __m256 xv = _mm256_loadu_ps(x + i);
            __m256 wv = _mm256_loadu_ps(w + i);
            __m256 r  = _mm256_mul_ps(_mm256_mul_ps(xv, invv), wv);
            _mm256_storeu_ps(x + i, r);
        }
        for (; i < d; i++) x[i] = x[i] * inv * w[i];
#else
        for (; i < d; i++) x[i] = x[i] * inv * w[i];
#endif
    } else {
        i = 0;
#ifdef __AVX2__
        __m256 invv = _mm256_set1_ps(inv);
        for (; i + 8 <= d; i += 8) {
            __m256 xv = _mm256_loadu_ps(x + i);
            _mm256_storeu_ps(x + i, _mm256_mul_ps(xv, invv));
        }
        for (; i < d; i++) x[i] = x[i] * inv;
#else
        for (; i < d; i++) x[i] = x[i] * inv;
#endif
    }
}

void wubumm_rmsnorm_batch(float *x, const float *w, long n, long d, float eps)
{
    if (!x || n <= 0 || d <= 0) return;
    for (long r = 0; r < n; r++) {
        wubumm_rmsnorm(x + r * d, w, d, eps);
    }
}
