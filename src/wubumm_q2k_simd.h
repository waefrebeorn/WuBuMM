/*
 * wubumm_q2k_simd.h — WuBuMM engine: SIMD-native Q2_K GEMV.
 *
 * AVX2-native Q2_K GEMV that operates directly on the 2-bit quantized
 * representation without dequantizing to FP32 first. This preserves
 * the 12x memory bandwidth savings of Q2_K.
 *
 * Pure C11 + AVX2, self-contained.
 */
#ifndef WUBUMM_Q2K_SIMD_H
#define WUBUMM_Q2K_SIMD_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

/* SIMD-native Q2_K GEMV: y[M] = W_q2k[M,K] * x[K]
 * Uses AVX2 for direct 2-bit unpacking and FMA accumulation. */
void wubumm_q2k_gemv_simd(const uint8_t *W_q2k, const float *x, float *y,
                          int M, int K);

/* Optimized AVX2 Q2_K GEMV with vectorized weight lookup. */
void wubumm_q2k_gemv_avx2(const uint8_t *W_q2k, const float *x, float *y,
                          int M, int K);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_Q2K_SIMD_H */
