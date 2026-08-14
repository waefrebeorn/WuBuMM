/*
 * wubumm_rmsnorm.h — RMSNorm for WuBuMM.
 *
 * Self-contained C11 module. Standard Pre-Norm normalization used by both
 * MiniMax-Music3's Qwen3 language model and MiniMax-H3's transformer blocks.
 *
 *   x_hat[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]
 *
 * AVX2+FMA path when compiled with -mavx2, scalar fallback otherwise.
 */
#ifndef WUBUMM_RMSNORM_H
#define WUBUMM_RMSNORM_H

#ifdef __cplusplus
extern "C" {
#endif

/* In-place or out-of-place RMSNorm over a single token vector of width d.
 * w[d] optional (identity if NULL). eps default 1e-5. */
void wubumm_rmsnorm(float *x, const float *w, long d, float eps);

/* Batch RMSNorm: n rows of width d, row stride = d (contiguous). */
void wubumm_rmsnorm_batch(float *x, const float *w, long n, long d, float eps);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_RMSNORM_H */
