/*
 * wubumm_q2k_fast.h — WuBuMM engine: Q2_K GEMV staying in quantized space.
 *
 * The key insight: never dequantize to FP32. The dot product is computed
 * using the formula: sum(q_i * x_i) = sum_mask1(x) + sum_mask2(x) + sum_mask3(x)
 * where maskN selects elements where q >= N.
 *
 * This keeps memory traffic at 2 bits/weight (12x less than FP32).
 *
 * Pure C11 + AVX2, self-contained.
 */
#ifndef WUBUMM_Q2K_FAST_H
#define WUBUMM_Q2K_FAST_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

/* Q2_K GEMV: y[M] = W_q2k[M,K] * x[K]
 * Stays in quantized space — no dequantize-to-FP32.
 * Uses the bsums trick: sum(q*x) = sum_mask1(x) + sum_mask2(x) + sum_mask3(x) */
void wubumm_q2k_gemv_quantized(const uint8_t *W_q2k, const float *x, float *y,
                                int M, int K);

/* Fully integer Q2_K GEMV using bitmask prefix sums. */
void wubumm_q2k_gemv_integer(const uint8_t *W_q2k, const float *x, float *y,
                              int M, int K);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_Q2K_FAST_H */
