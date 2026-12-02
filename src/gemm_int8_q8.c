/* int8 x int8 GEMM via AVX2 `vpmaddubsw` -- the Q8_0 shape llama.cpp uses, for the H3 MLP/attention
 * projections.
 *
 * Why this exists: our f32-activation kernel converts every int8 weight to f32 and burns one FMA per 8
 * MACs, so it tops out around 200 GFLOP/s on this Zen 2 part (748 GFLOP/s of f32 peak, and no VNNI on
 * Zen 2 -- there is no int8 dot instruction, only the u8 x s8 multiply-add). `vpmaddubsw` does 32 MACs in
 * one instruction, so the same FLOP budget needs ~4x fewer instructions; the sign fix-ups cost ~3 ops per
 * 32 weights, leaving roughly 2-3x.
 *
 * The weights are already int8 (they are int8 on disk). Only the ACTIVATION is quantized here, per token
 * row, which is where the accuracy question lives:
 *
 *     scale = amax(row) / 127          q = clamp(lrintf(a / scale), -127, 127)
 *     sum(w*q) is exact in int32; the row result is (int32 acc) * scale_b[r] * scale_a[s]
 *
 * A row-quantization error of 1/127 of the row peak averages down over K terms, so a single GEMM dot lands
 * near cos 0.99997 against the f32 path -- verify with tools/bench_gemm_mr8.c before trusting it.
 *
 * Sign trick, per 32-weight chunk (identical to ggml_vec_dot_q8_0_q8_0):
 *     q_abs    = sign_epi8(q, q)            |q|  in [0,127]  (fits the u8 operand)
 *     w_signed = sign_epi8(w, q)            w * sign(q)     (fits the s8 operand)
 *     p16      = maddubs(q_abs, w_signed)   pairs summed into i16  (= w*q, two at a time)
 *     acc     += madd(p16, 1)               pairs summed into i32
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif

static inline int32_t hsum_i32_avx2(__m256i v)
{
#ifdef __AVX2__
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
#else
    (void)v;
    return 0;
#endif
}

/* Quantize one activation row to int8. Returns the row scale (0 when the row is all zeros). */
static float quant_row(const float *a, int K, int8_t *q)
{
    float amax = 0.0f;
    for (int k = 0; k < K; k++) {
        const float v = fabsf(a[k]);
        if (v > amax) amax = v;
    }
    if (!(amax > 0.0f)) { memset(q, 0, (size_t)K); return 0.0f; }
    const float scale = amax / 127.0f;
    const float inv = 1.0f / scale;
    for (int k = 0; k < K; k++) {
        int v = (int)lrintf(a[k] * inv);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        q[k] = (int8_t)v;
    }
    return scale;
}

static int32_t dot_q8(const int8_t *w, const int8_t *q, int K)
{
#ifdef __AVX2__
    __m256i acc = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi16(1);
    int k = 0;
    for (; k + 32 <= K; k += 32) {
        const __m256i wv = _mm256_loadu_si256((const __m256i *)(const void *)(w + k));
        const __m256i qv = _mm256_loadu_si256((const __m256i *)(const void *)(q + k));
        const __m256i q_abs = _mm256_sign_epi8(qv, qv);
        const __m256i w_sgn = _mm256_sign_epi8(wv, qv);
        const __m256i p16 = _mm256_maddubs_epi16(q_abs, w_sgn);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, one));
    }
    int32_t s = hsum_i32_avx2(acc);
    for (; k < K; k++) s += (int32_t)w[k] * (int32_t)q[k];
    return s;
#else
    int32_t s = 0;
    for (int k = 0; k < K; k++) s += (int32_t)w[k] * (int32_t)q[k];
    return s;
#endif
}

/* C[s*M + r] = sum_k B[r*K+k]*scale_b[r] * A[s*K+k] */
int gemm_q8_f32(const int8_t *B, const float *scale_b, const float *A, float *C,
                int M, int K, int N)
{
    if (!B || !scale_b || !A || !C || M <= 0 || K <= 0 || N <= 0) return -1;

    /* One quantization pass over all tokens, then the weight sweep reads int8 only. This is the same
     * amortization the token tiling gives the f32 path: quantize once per GEMM, not once per row. */
    int8_t *Aq = (int8_t *)malloc((size_t)N * K);
    float *as = (float *)malloc((size_t)N * sizeof(float));
    if (!Aq || !as) { free(Aq); free(as); return -1; }
    for (int s = 0; s < N; s++) as[s] = quant_row(A + (size_t)s * K, K, Aq + (size_t)s * K);

    /* Token tiling keeps the int8 activation panel in L3; 8 MiB of int8 is 8x the token count the f32
     * kernel affords, which is the other half of why this path scales. */
    int NT = (int)((8u << 20) / (size_t)K);
    NT -= NT % 8;
    if (NT < 8) NT = 8;
    if (NT > N) NT = N;

    for (int s0 = 0; s0 < N; s0 += NT) {
        const int s1 = (s0 + NT < N) ? s0 + NT : N;
#pragma omp parallel for schedule(static)
        for (int r = 0; r < M; r++) {
            const int8_t *wrow = B + (size_t)r * K;
            const float sb = scale_b[r];
            for (int s = s0; s < s1; s++) {
                const int32_t acc = dot_q8(wrow, Aq + (size_t)s * K, K);
                C[(size_t)s * M + r] = (float)acc * sb * as[s];
            }
        }
    }

    free(Aq);
    free(as);
    return 0;
}
