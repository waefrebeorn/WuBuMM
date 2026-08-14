/*
 * wubumm_q2k.h — WuBuMM engine: native Q2_K quantized GEMM.
 *
 * Operates directly on Q2_K quantized weights WITHOUT dequantizing.
 * This is the key speedup: read 84 bytes per 256 weights (vs 1024 FP32).
 *
 * Q2_K block layout (84 bytes = 256 elements):
 *   scales[16] : 16 bytes, each byte = 2 x 4-bit (low=dl_scale, high=ml_scale)
 *   qs[64]     : 64 bytes = 256 x 2-bit values, packed 4 per byte
 *   d          : FP16, global scale (2 bytes)
 *   dmin       : FP16, global min (2 bytes)
 *
 * Dequantize formula: w[i] = d * (scales[g] & 0xF) * q_val - dmin * (scales[g] >> 4)
 *   where g = i // 16 (scale group 0..15)
 *         q_val = (qs[byte] >> (2*bit)) & 3  ∈ {0,1,2,3}
 *
 * Pure C11 + AVX2, self-contained.
 */
#ifndef WUBUMM_Q2K_H
#define WUBUMM_Q2K_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <stddef.h>

#define Q2K_BLOCK_SIZE       84   /* bytes per block */
#define Q2K_QUANTS_PER_BLOCK 256

/*
 * Native Q2_K GEMV: y[M] = W_q2k[M,K] * x[K]
 * W_q2k is Q2_K quantized weights, row-major blocks.
 * Each row of M has K/Q2K_QUANT_PER_BLOCK blocks.
 * x is FP32 input vector of length K.
 * y is FP32 output vector of length M.
 */
void wubumm_q2k_gemv(const uint8_t *W_q2k, const float *x, float *y,
                     int M, int K);

/*
 * Native Q2_K GEMM: C[M,K_out] = A_q2k[M,N] * B[N,K_out]
 * A_q2k is Q2_K quantized. B and C are FP32.
 */
void wubumm_q2k_gemm(const uint8_t *A_q2k, const float *B, float *C,
                     int M, int N, int K_out);

/*
 * Dequantize a single Q2_K block to FP32 (for verification).
 */
void wubumm_q2k_dequantize_block(const uint8_t *block, float *out);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_Q2K_H */
