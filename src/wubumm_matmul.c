/*
 * AVX2 FMA + OpenMP GEMV: W[M,K]·x[K] -> y[M]. BF16, NF4, F32 paths.
 * BF16 uses wubumm_gemv_bf16_mt; if compiled without AVX2 the code falls back to
 * otherwise scalar fallback. Bit-exact accumulation in float, same order
 * as the scalar reference so A/B tests are meaningful.
 */
#include "wubumm_matmul.h"
#include "wubumm_nf4.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif

/* BF16 -> F32 (used by the gemv_bf16 tail and scalar path). */
static inline float wubumm_bf16_to_f32(uint16_t b) {
    uint32_t v = (uint32_t)b << 16;
    float f; memcpy(&f, &v, 4); return f;
}

/* y[M] = W[M,K] · x[K], F32 row-major weights. */
void wubumm_gemv_f32(const float *W, const float *x, float *y, long M, long K)
{
    if (!W || !x || !y || M <= 0 || K <= 0) return;

#ifdef __AVX2__
    for (long m = 0; m < M; m++) {
        const float *wrow = W + (size_t)m * K;
        __m256 acc = _mm256_setzero_ps();
        long k = 0;
        for (; k + 8 <= K; k += 8) {
            __m256 wv = _mm256_loadu_ps(wrow + k);
            __m256 xv = _mm256_loadu_ps(x + k);
            acc = _mm256_fmadd_ps(wv, xv, acc);
        }
        /* horizontal sum */
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 s  = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        float sum = _mm_cvtss_f32(s);
        for (; k < K; k++) sum += wrow[k] * x[k];  /* tail */
        y[m] = sum;
    }
#else
    for (long m = 0; m < M; m++) {
        const float *wrow = W + (size_t)m * K;
        float sum = 0.0f;
        for (long k = 0; k < K; k++) sum += wrow[k] * x[k];
        y[m] = sum;
    }
#endif
}

/* y[M] = W[M,K] · x[K] + b[M] */
void wubumm_gemv_f32_bias(const float *W, const float *x, const float *b,
                          float *y, long M, long K)
{
    wubumm_gemv_f32(W, x, y, M, K);
    if (b) {
        for (long m = 0; m < M; m++) y[m] += b[m];
    }
}

/* y[M] = Wnf4[M,K] · x[K]; dequantizes each row then dot with x. */
void wubumm_gemv_nf4(const unsigned char *Wnf4, float scale,
                     const float *x, float *y, long M, long K)
{
    if (!Wnf4 || !x || !y || M <= 0 || K <= 0) return;

    long row_bytes = wubumm_nf4_row_bytes(K);
    /* Reused dequant buffer, grown once. Avoids a per-call malloc in the hot
     * per-token inference path. Thread-local so multiple threads don't clash. */
    static _Thread_local float *wk = NULL;
    static _Thread_local long wk_cap = 0;
    if (wk_cap < K) {
        float *nw = (float *)realloc(wk, (size_t)K * sizeof(float));
        if (!nw) return;
        wk = nw; wk_cap = K;
    }

    for (long m = 0; m < M; m++) {
        const unsigned char *row = Wnf4 + (size_t)m * row_bytes;
        wubumm_nf4_dequantize_row(row, wk, scale, K);
        float sum = 0.0f;
        for (long k = 0; k < K; k++) sum += wk[k] * x[k];
        y[m] = sum;
    }
}

/* y[M] = Wbf16[M,K] · x[K]. Wbf16 stores K uint16 BF16 codes per row
 * (row_bytes = K*2). Read 16-bit weights, widen to F32 in-register, FMA.
 * Halves memory traffic vs F32 — the #1 memory-bandwidth win for inference.
 * AVX2 path: load 8 bf16 (16 bytes) as __m256i, widen to __m256 f32, FMA. */

/* SIMD dot of one BF16 row against x[K]. Shared by the single- and
 * multi-threaded paths so they are bit-identical (same accumulation order). */
static float bf16_row_dot(const uint16_t *row, const float *x, long K)
{
#ifdef __AVX2__
    __m256 acc = _mm256_setzero_ps();
    long k = 0;
    for (; k + 8 <= K; k += 8) {
        __m128i b = _mm_loadu_si128((const __m128i *)(row + k));
        __m256i w = _mm256_cvtepu16_epi32(b);          /* u32[8] */
        w = _mm256_slli_epi32(w, 16);                  /* bf16 in high half */
        __m256 wv = _mm256_castsi256_ps(w);            /* reinterpret as f32 */
        __m256 xv = _mm256_loadu_ps(x + k);
        acc = _mm256_fmadd_ps(wv, xv, acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; k < K; k++) sum += wubumm_bf16_to_f32(row[k]) * x[k];  /* tail */
    return sum;
#else
    float sum = 0.0f;
    for (long k = 0; k < K; k++) sum += wubumm_bf16_to_f32(row[k]) * x[k];
    return sum;
#endif
}

void wubumm_gemv_bf16(const uint16_t *Wbf16, const float *x, float *y,
                      long M, long K)
{
    if (!Wbf16 || !x || !y || M <= 0 || K <= 0) return;
    for (long m = 0; m < M; m++) {
        y[m] = bf16_row_dot(Wbf16 + (size_t)m * K, x, K);
    }
}

/* F32 weight -> BF16 storage (one-time at load). Rounds to nearest even. */
void wubumm_f32_to_bf16(const float *src, uint16_t *dst, long n)
{
    for (long i = 0; i < n; i++) {
        uint32_t u; memcpy(&u, &src[i], 4);
        uint32_t rounded = (u + 0x7fff + ((u >> 16) & 1)) >> 16;  /* round-to-nearest-even */
        dst[i] = (uint16_t)rounded;
    }
}

void wubumm_bf16_to_f32_row(const uint16_t *src, float *dst, long n)
{
    for (long i = 0; i < n; i++) dst[i] = wubumm_bf16_to_f32(src[i]);
}

/* Threaded BF16 gemv: OpenMP over the M rows. On the Ryzen 5 3600 (6 physical
 * cores) the FFN (4096x12288) and lm_head (200000x4096) gemvs are the hot
 * memory-bound kernels — parallelizing M is the #2 win after BF16 itself.
 * Falls back to single-thread if not compiled with -fopenmp. */
#ifdef _OPENMP
void wubumm_gemv_bf16_mt(const uint16_t *Wbf16, const float *x, float *y,
                         long M, long K)
{
    if (!Wbf16 || !x || !y || M <= 0 || K <= 0) return;
    long nthreads = (M > 256) ? 6 : 1;   /* only parallelize big gemvs */
    if (nthreads > 1) {
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (long m = 0; m < M; m++) {
            y[m] = bf16_row_dot(Wbf16 + (size_t)m * K, x, K);
        }
    } else {
        wubumm_gemv_bf16(Wbf16, x, y, M, K);
    }
}
#else
void wubumm_gemv_bf16_mt(const uint16_t *Wbf16, const float *x, float *y,
                         long M, long K)
{
    wubumm_gemv_bf16(Wbf16, x, y, M, K);
}
#endif

/* Batched BF16 GEMM: C[M,N] = A[M,K] * B[N,K]^T (B is BF16) */
void wubumm_gemm_bf16(const float *A, const uint16_t *B_bf16, float *C,
                      long M, long K, long N) {
    #pragma omp parallel for schedule(static)
    for (long m = 0; m < M; m++) {
        const float *a_row = A + (size_t)m * K;
        float *c_row = C + (size_t)m * N;
        for (long n = 0; n < N; n++) {
            const uint16_t *b_row = B_bf16 + (size_t)n * K;
            float sum = 0.0f;
            #ifdef __AVX2__
            __m256 acc = _mm256_setzero_ps();
            long k = 0;
            for (; k + 8 <= K; k += 8) {
                __m128i b = _mm_loadu_si128((const __m128i *)(b_row + k));
                __m256i w = _mm256_cvtepu16_epi32(b);
                w = _mm256_slli_epi32(w, 16);
                __m256 wv = _mm256_castsi256_ps(w);
                __m256 xv = _mm256_loadu_ps(a_row + k);
                acc = _mm256_fmadd_ps(wv, xv, acc);
            }
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 s = _mm_add_ps(lo, hi);
            s = _mm_hadd_ps(s, s);
            s = _mm_hadd_ps(s, s);
            sum = _mm_cvtss_f32(s);
            for (; k < K; k++) sum += a_row[k] * wubumm_bf16_to_f32(b_row[k]);
            #else
            for (long k = 0; k < K; k++) sum += a_row[k] * wubumm_bf16_to_f32(b_row[k]);
            #endif
            c_row[n] = sum;
        }
    }
}
