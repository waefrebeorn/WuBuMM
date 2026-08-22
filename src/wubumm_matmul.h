/*
 * wubumm_matmul.h — AVX2 quantized/F32 matmul for WuBuMM.
 *
 * Self-contained C11 module. The workhorse for both MiniMax-Music3 and
 * MiniMax-H3 linear layers (Qwen3 GQA projections, flow-matching transformer
 * linears, RVQ/vocoder linears).
 *
 * Supports:
 *   - F32 weights (y = W·x, W is [M,K] row-major)
 *   - NF4 weights (packed 2 codes/byte, per-tensor scale) via wubumm_nf4
 *
 * AVX2 + FMA when available (fallback scalar). Zero external deps.
 */
#ifndef WUBUMM_MATMUL_H
#define WUBUMM_MATMUL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* y[M] = W[M,K] · x[K]  (F32 row-major weights). AVX2 when compiled with -mavx2. */
void wubumm_gemv_f32(const float *W, const float *x, float *y, long M, long K);

/* y[M] = Wnf4[M,K] · x[K]. Wnf4 packs K codes per row (wubumm_nf4_row_bytes(K)).
 * scale is the per-tensor NF4 scale. Dequantizes per row on the fly. */
void wubumm_gemv_nf4(const unsigned char *Wnf4, float scale,
                     const float *x, float *y, long M, long K);

/* y[M] = W[M,K] · x[K] + b[M] (fused bias). */
void wubumm_gemv_f32_bias(const float *W, const float *x, const float *b,
                          float *y, long M, long K);

/* y[M] = Wbf16[M,K] · x[K] — BF16 weights, FP32 accum (halves mem traffic). */
void wubumm_gemv_bf16(const uint16_t *Wbf16, const float *x, float *y,
                      long M, long K);

/* One-time F32->BF16 conversion (round-to-nearest-even). */
void wubumm_f32_to_bf16(const float *src, uint16_t *dst, long n);

/* Convert a BF16 row to F32 (dst[n]). */
void wubumm_bf16_to_f32_row(const uint16_t *src, float *dst, long n);

/* Threaded BF16 gemv (OpenMP over M; needs -fopenmp). */
void wubumm_gemv_bf16_mt(const uint16_t *Wbf16, const float *x, float *y,
                         long M, long K);

/* Batched BF16 GEMM: C[M,N] = A[M,K] * B[N,K]^T where B is BF16.
 * A is F32 row-major, B is BF16 row-major, C is F32 row-major.
 * This is the batched version: processes all M rows with OpenMP.
 * Much more efficient than M separate GEMV calls. */
void wubumm_gemm_bf16(const float *A, const uint16_t *B_bf16, float *C,
                      long M, long K, long N);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_MATMUL_H */
