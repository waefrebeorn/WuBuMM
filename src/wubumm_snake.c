/*
 * wubumm_snake.c — WuBuMM engine: Snake activation for audio models.
 *
 * Snake: x + (1/alpha) * sin(alpha*x)^2
 * Uses folded sin for speed (6.6x faster than libm).
 */
#include "wubumm_snake.h"
#include "wubumm_folded.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif

void wubumm_snake(const float *x, float *out, const float *alpha,
                  int n, int channels)
{
    if (!x || !out || !alpha || n <= 0 || channels <= 0) return;

#ifdef __AVX2__
    for (int c = 0; c < channels; c++) {
        float a = alpha[c];
        float inv_a = 1.0f / a;
        __m256 va = _mm256_set1_ps(a);
        __m256 vinv_a = _mm256_set1_ps(inv_a);
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 xv = _mm256_loadu_ps(x + c * n + i);
            __m256 ax = _mm256_mul_ps(va, xv);
            /* sin via folded — extract to float array, compute, load back */
            float tmp[8];
            _mm256_storeu_ps(tmp, ax);
            for (int j = 0; j < 8; j++) tmp[j] = wubumm_sin_folded(tmp[j]);
            __m256 sv = _mm256_loadu_ps(tmp);
            __m256 result = _mm256_add_ps(xv, _mm256_mul_ps(vinv_a, _mm256_mul_ps(sv, sv)));
            _mm256_storeu_ps(out + c * n + i, result);
        }
        for (; i < n; i++) {
            float val = a * x[c * n + i];
            float s = wubumm_sin_folded(val);
            out[c * n + i] = x[c * n + i] + inv_a * s * s;
        }
    }
#else
    for (int c = 0; c < channels; c++) {
        float a = alpha[c];
        float inv_a = 1.0f / a;
        for (int i = 0; i < n; i++) {
            float val = a * x[c * n + i];
            float s = sinf(val);
            out[c * n + i] = x[c * n + i] + inv_a * s * s;
        }
    }
#endif
}

void wubumm_snake_avx2(const float *x, float *out, const float *alpha,
                       int n, int channels)
{
    /* Same as above — the default path already uses AVX2 when available */
    wubumm_snake(x, out, alpha, n, channels);
}
