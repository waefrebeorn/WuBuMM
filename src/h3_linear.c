/* h3_linear.c — the token refiner's matmul kernels. See the header for why there are three. */
#include "h3_linear.h"

#include <immintrin.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

void h3_linear_naive(float *out, const float *x, const float *w, int M, int N, int K) {
    int m;
    #pragma omp parallel for schedule(static)
    for (m = 0; m < M; m++) {
        const float *xm = x + (size_t)m * K;
        float *om = out + (size_t)m * N;
        for (int n = 0; n < N; n++) {
            const float *wn = w + (size_t)n * K;
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += xm[k] * wn[k];
            om[n] = acc;
        }
    }
}

/* One MB-token block: weights (now f32) streamed once per block instead of once per token. */
void h3_linear_blocked8(float *out, const float *x, const float *w, int M, int N, int K) {
    int m0;
    #pragma omp parallel for schedule(static)
    for (m0 = 0; m0 < M; m0 += 8) {
        const int mb = (M - m0 < 8) ? (M - m0) : 8;
        __m256 acc[8];
        for (int n = 0; n < N; n++) {
            const float *wn = w + (size_t)n * K;
            for (int j = 0; j < mb; j++) acc[j] = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                const __m256 wv = _mm256_loadu_ps(wn + k);
                for (int j = 0; j < mb; j++) {
                    const __m256 xv = _mm256_loadu_ps(x + (size_t)(m0 + j) * K + k);
                    acc[j] = _mm256_fmadd_ps(xv, wv, acc[j]);
                }
            }
            for (int j = 0; j < mb; j++) {
                __m128 lo = _mm256_castps256_ps128(acc[j]);
                __m128 hi = _mm256_extractf128_ps(acc[j], 1);
                lo = _mm_add_ps(lo, hi);
                lo = _mm_hadd_ps(lo, lo);
                lo = _mm_hadd_ps(lo, lo);
                float sum = _mm_cvtss_f32(lo);
                for (int kk = k; kk < K; kk++)
                    sum += x[(size_t)(m0 + j) * K + kk] * wn[kk];
                out[(size_t)(m0 + j) * N + n] = sum;
            }
        }
    }
}

static inline float bf16_to_f32_bits(uint16_t hv) {
    const uint32_t v = (uint32_t)hv << 16;
    float f;
    memcpy(&f, &v, 4);
    return f;
}

/* Same order as blocked8; weights widened in-register from bf16. Bit-identical to blocked8. */
void h3_linear_bf16(float *out, const float *x, const uint16_t *w, int M, int N, int K) {
    int m0;
    #pragma omp parallel for schedule(static)
    for (m0 = 0; m0 < M; m0 += 8) {
        const int mb = (M - m0 < 8) ? (M - m0) : 8;
        __m256 acc[8];
        for (int n = 0; n < N; n++) {
            const uint16_t *wn = w + (size_t)n * K;
            for (int j = 0; j < mb; j++) acc[j] = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                const __m128i h = _mm_loadu_si128((const __m128i *)(const void *)(wn + k));
                const __m256 wv =
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
                for (int j = 0; j < mb; j++) {
                    const __m256 xv = _mm256_loadu_ps(x + (size_t)(m0 + j) * K + k);
                    acc[j] = _mm256_fmadd_ps(xv, wv, acc[j]);
                }
            }
            for (int j = 0; j < mb; j++) {
                __m128 lo = _mm256_castps256_ps128(acc[j]);
                __m128 hi = _mm256_extractf128_ps(acc[j], 1);
                lo = _mm_add_ps(lo, hi);
                lo = _mm_hadd_ps(lo, lo);
                lo = _mm_hadd_ps(lo, lo);
                float sum = _mm_cvtss_f32(lo);
                for (int kk = k; kk < K; kk++)
                    sum += x[(size_t)(m0 + j) * K + kk] * bf16_to_f32_bits(wn[kk]);
                out[(size_t)(m0 + j) * N + n] = sum;
            }
        }
    }
}
