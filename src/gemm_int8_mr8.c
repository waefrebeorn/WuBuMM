/* int8 x f32 GEMM, 8 rows x 8 tokens register tile with the weight block packed once to f32.
 *
 * Why this exists (measured, not assumed):
 *   the shipped per-row dot kernel runs at ~30 GFLOP/s on one thread -- the same number WuBuTiling
 *   measures for a *scalar* i-k-j loop (32.7), i.e. the AVX2 path was leaving the whole register tile on
 *   the table. It also converted every int8 weight to f32 inside the token loop, so each weight was
 *   converted once per token instead of once per run.
 *
 * Shape of the fix, both parts from WuBuTiling's packed microkernel result:
 *   1. pack the current 8-row weight block into an f32 panel laid out [K][8] -- one conversion per
 *      weight, then reused by every token in the tile;
 *   2. hold eight __m256 accumulators, one per token, each covering the 8 rows, and consume the panel
 *      with one 32-byte load feeding eight FMAs.
 *
 * C is [token][row] (C[s * M + r]), matching the rest of the engine.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

void gemm_int8_f32_rowdot(const int8_t *B, const float *scale_b, const float *A, float *C,
                          int M, int K, int N);

/* scale vector for one 8-row block */
#ifdef __AVX2__
static inline __m256 sc8(const float *s, int r0) { return _mm256_loadu_ps(s + r0); }
#endif

int gemm_int8_f32_mr8(const int8_t *B, const float *scale_b, const float *A, float *C,
                      int M, int K, int N)
{
#ifndef __AVX2__
    gemm_int8_f32_rowdot(B, scale_b, A, C, M, K, N);
    return 0;
#else
    if (M < 8 || K < 8 || N < 1) {
        gemm_int8_f32_rowdot(B, scale_b, A, C, M, K, N);
        return 0;
    }

    /* token tile: keep the activation panel inside 8 MiB of L3 while rows sweep it */
    int NT = (int)((12u << 20) / ((size_t)K * 4u));
    { /* NT is the single biggest lever on whether the activation panel stays in L3 -- sweep it */ 
      const char *nt_env = getenv("H3_GEMM_NT");
      if (nt_env && atoi(nt_env) > 0) NT = atoi(nt_env);
    }
    NT -= NT % 8;
    if (NT < 8) NT = 8;
    if (NT > N) NT = N;

    float *wp = (float *)malloc((size_t)8 * (size_t)K * sizeof(float));
    if (!wp) {
        gemm_int8_f32_rowdot(B, scale_b, A, C, M, K, N);
        return 0;
    }

    const int r8 = M - (M % 8);

    for (int s0 = 0; s0 < N; s0 += NT) {
        const int s1 = (s0 + NT < N) ? s0 + NT : N;

        for (int r0 = 0; r0 < r8; r0 += 8) {
            /* pack this row block as [K][8] f32 -- one conversion per weight for the whole token tile */
            for (int k = 0; k < K; k++) {
                float *dst = wp + (size_t)k * 8;
                dst[0] = (float)(int32_t)B[(size_t)(r0 + 0) * K + k];
                dst[1] = (float)(int32_t)B[(size_t)(r0 + 1) * K + k];
                dst[2] = (float)(int32_t)B[(size_t)(r0 + 2) * K + k];
                dst[3] = (float)(int32_t)B[(size_t)(r0 + 3) * K + k];
                dst[4] = (float)(int32_t)B[(size_t)(r0 + 4) * K + k];
                dst[5] = (float)(int32_t)B[(size_t)(r0 + 5) * K + k];
                dst[6] = (float)(int32_t)B[(size_t)(r0 + 6) * K + k];
                dst[7] = (float)(int32_t)B[(size_t)(r0 + 7) * K + k];
            }
            const __m256 sv = sc8(scale_b, r0);

#pragma omp parallel for schedule(static)
            for (int s = s0; s < s1; s += 8) {
                if (s + 8 <= s1) {
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                    __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                    const float *p0 = A + (size_t)(s + 0) * K;
                    const float *p1 = A + (size_t)(s + 1) * K;
                    const float *p2 = A + (size_t)(s + 2) * K;
                    const float *p3 = A + (size_t)(s + 3) * K;
                    const float *p4 = A + (size_t)(s + 4) * K;
                    const float *p5 = A + (size_t)(s + 5) * K;
                    const float *p6 = A + (size_t)(s + 6) * K;
                    const float *p7 = A + (size_t)(s + 7) * K;
                    int k = 0;
                    for (; k + 4 <= K; k += 4) {
                        const __m256 w0 = _mm256_loadu_ps(wp + (size_t)(k + 0) * 8);
                        const __m256 w1 = _mm256_loadu_ps(wp + (size_t)(k + 1) * 8);
                        const __m256 w2 = _mm256_loadu_ps(wp + (size_t)(k + 2) * 8);
                        const __m256 w3 = _mm256_loadu_ps(wp + (size_t)(k + 3) * 8);
                        a0 = _mm256_fmadd_ps(_mm256_set1_ps(p0[k + 0]), w0, a0);
                        a0 = _mm256_fmadd_ps(_mm256_set1_ps(p0[k + 1]), w1, a0);
                        a0 = _mm256_fmadd_ps(_mm256_set1_ps(p0[k + 2]), w2, a0);
                        a0 = _mm256_fmadd_ps(_mm256_set1_ps(p0[k + 3]), w3, a0);
                        a1 = _mm256_fmadd_ps(_mm256_set1_ps(p1[k + 0]), w0, a1);
                        a1 = _mm256_fmadd_ps(_mm256_set1_ps(p1[k + 1]), w1, a1);
                        a1 = _mm256_fmadd_ps(_mm256_set1_ps(p1[k + 2]), w2, a1);
                        a1 = _mm256_fmadd_ps(_mm256_set1_ps(p1[k + 3]), w3, a1);
                        a2 = _mm256_fmadd_ps(_mm256_set1_ps(p2[k + 0]), w0, a2);
                        a2 = _mm256_fmadd_ps(_mm256_set1_ps(p2[k + 1]), w1, a2);
                        a2 = _mm256_fmadd_ps(_mm256_set1_ps(p2[k + 2]), w2, a2);
                        a2 = _mm256_fmadd_ps(_mm256_set1_ps(p2[k + 3]), w3, a2);
                        a3 = _mm256_fmadd_ps(_mm256_set1_ps(p3[k + 0]), w0, a3);
                        a3 = _mm256_fmadd_ps(_mm256_set1_ps(p3[k + 1]), w1, a3);
                        a3 = _mm256_fmadd_ps(_mm256_set1_ps(p3[k + 2]), w2, a3);
                        a3 = _mm256_fmadd_ps(_mm256_set1_ps(p3[k + 3]), w3, a3);
                        a4 = _mm256_fmadd_ps(_mm256_set1_ps(p4[k + 0]), w0, a4);
                        a4 = _mm256_fmadd_ps(_mm256_set1_ps(p4[k + 1]), w1, a4);
                        a4 = _mm256_fmadd_ps(_mm256_set1_ps(p4[k + 2]), w2, a4);
                        a4 = _mm256_fmadd_ps(_mm256_set1_ps(p4[k + 3]), w3, a4);
                        a5 = _mm256_fmadd_ps(_mm256_set1_ps(p5[k + 0]), w0, a5);
                        a5 = _mm256_fmadd_ps(_mm256_set1_ps(p5[k + 1]), w1, a5);
                        a5 = _mm256_fmadd_ps(_mm256_set1_ps(p5[k + 2]), w2, a5);
                        a5 = _mm256_fmadd_ps(_mm256_set1_ps(p5[k + 3]), w3, a5);
                        a6 = _mm256_fmadd_ps(_mm256_set1_ps(p6[k + 0]), w0, a6);
                        a6 = _mm256_fmadd_ps(_mm256_set1_ps(p6[k + 1]), w1, a6);
                        a6 = _mm256_fmadd_ps(_mm256_set1_ps(p6[k + 2]), w2, a6);
                        a6 = _mm256_fmadd_ps(_mm256_set1_ps(p6[k + 3]), w3, a6);
                        a7 = _mm256_fmadd_ps(_mm256_set1_ps(p7[k + 0]), w0, a7);
                        a7 = _mm256_fmadd_ps(_mm256_set1_ps(p7[k + 1]), w1, a7);
                        a7 = _mm256_fmadd_ps(_mm256_set1_ps(p7[k + 2]), w2, a7);
                        a7 = _mm256_fmadd_ps(_mm256_set1_ps(p7[k + 3]), w3, a7);
                    }
                    for (; k < K; k++) {
                        const __m256 w = _mm256_loadu_ps(wp + (size_t)k * 8);
                        a0 = _mm256_fmadd_ps(_mm256_set1_ps(p0[k]), w, a0);
                        a1 = _mm256_fmadd_ps(_mm256_set1_ps(p1[k]), w, a1);
                        a2 = _mm256_fmadd_ps(_mm256_set1_ps(p2[k]), w, a2);
                        a3 = _mm256_fmadd_ps(_mm256_set1_ps(p3[k]), w, a3);
                        a4 = _mm256_fmadd_ps(_mm256_set1_ps(p4[k]), w, a4);
                        a5 = _mm256_fmadd_ps(_mm256_set1_ps(p5[k]), w, a5);
                        a6 = _mm256_fmadd_ps(_mm256_set1_ps(p6[k]), w, a6);
                        a7 = _mm256_fmadd_ps(_mm256_set1_ps(p7[k]), w, a7);
                    }
                    _mm256_storeu_ps(C + (size_t)(s + 0) * M + r0, _mm256_mul_ps(a0, sv));
                    _mm256_storeu_ps(C + (size_t)(s + 1) * M + r0, _mm256_mul_ps(a1, sv));
                    _mm256_storeu_ps(C + (size_t)(s + 2) * M + r0, _mm256_mul_ps(a2, sv));
                    _mm256_storeu_ps(C + (size_t)(s + 3) * M + r0, _mm256_mul_ps(a3, sv));
                    _mm256_storeu_ps(C + (size_t)(s + 4) * M + r0, _mm256_mul_ps(a4, sv));
                    _mm256_storeu_ps(C + (size_t)(s + 5) * M + r0, _mm256_mul_ps(a5, sv));
                    _mm256_storeu_ps(C + (size_t)(s + 6) * M + r0, _mm256_mul_ps(a6, sv));
                    _mm256_storeu_ps(C + (size_t)(s + 7) * M + r0, _mm256_mul_ps(a7, sv));
                } else {
                    for (int t = s; t < s1; t++) {
                        const float *a = A + (size_t)t * K;
                        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        for (int k = 0; k < K; k++) {
                            const float av = a[k];
                            const float *w = wp + (size_t)k * 8;
                            acc[0] += av * w[0]; acc[1] += av * w[1];
                            acc[2] += av * w[2]; acc[3] += av * w[3];
                            acc[4] += av * w[4]; acc[5] += av * w[5];
                            acc[6] += av * w[6]; acc[7] += av * w[7];
                        }
                        for (int i = 0; i < 8; i++)
                            C[(size_t)t * M + r0 + i] = acc[i] * scale_b[r0 + i];
                    }
                }
            }
        }

        /* row tail (M % 8): plain dot products */
        for (int r = r8; r < M; r++) {
            const int8_t *wrow = B + (size_t)r * K;
            const float sc = scale_b[r];
            for (int s = s0; s < s1; s++) {
                const float *x = A + (size_t)s * K;
                __m256 sum = _mm256_setzero_ps();
                int k = 0;
                for (; k + 8 <= K; k += 8) {
                    __m128i w8 = _mm_loadl_epi64((const __m128i *)(wrow + k));
                    __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8));
                    sum = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + k), sum);
                }
                float tmp[8];
                _mm256_storeu_ps(tmp, sum);
                float acc = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
                for (; k < K; k++) acc += (float)(int32_t)wrow[k] * x[k];
                C[(size_t)s * M + r] = acc * sc;
            }
        }
    }

    free(wp);
    return 0;
#endif
}
