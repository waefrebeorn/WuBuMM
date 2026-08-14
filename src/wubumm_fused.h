/*
 * wubumm_fused.h — WuBuMM engine: fused kernels for maximum throughput.
 *
 * Fused operations that combine multiple small kernels into one pass
 * to reduce memory bandwidth (the bottleneck for inference):
 *
 *   - Fused QKV: one gemv over [Wq|Wk|Wv] instead of three separate gemvs
 *   - Fused RMSNorm + residual add: one pass instead of two
 *   - Fused SiLU + gate multiply: avoid separate write/read
 *   - Fused softmax + weighted-sum: online softmax, single pass over V
 *
 * Pure C11 + AVX2, self-contained. Opaque structs, minimal includes.
 */
#ifndef WUBUMM_FUSED_H
#define WUBUMM_FUSED_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fused QKV projection: q = Wq·x, k = Wk·x, v = Wv·x in one pass.
 * Instead of 3 separate gemvs (3 reads of x, 3 writes of output),
 * we read x once and accumulate into all three outputs.
 * Wq/Wk/Wv are [out_dim, in_dim] row-major BF16.
 * Returns q, k, v each [out_dim].
 * Uses OpenMP when compiled with -fopenmp. */
void wubumm_fused_qkv_bf16(const uint16_t *Wq, const uint16_t *Wk,
                           const uint16_t *Wv, const float *x,
                           float *q, float *k, float *v,
                           int out_dim, int in_dim);

/* Fused QKV for F32 weights. */
void wubumm_fused_qkv_f32(const float *Wq, const float *Wk,
                          const float *Wv, const float *x,
                          float *q, float *k, float *v,
                          int out_dim, int in_dim);

/* Fused RMSNorm + residual add in one pass.
 * y[i] = (x[i] - mean) * inv_std * weight[i] + bias[i] + residual[i]
 * Avoids a separate read/write of x for the residual. */
void wubumm_fused_norm_residual(float *x, const float *weight,
                                const float *bias, const float *residual,
                                int d, float eps);

/* Fused SiLU gate: out[i] = gate[i] * silu(up[i])
 * Single pass, no intermediate buffer. */
void wubumm_fused_silu_gate(float *gate, const float *up, int d);

/* Online fused attention: computes softmax(scores) * V in one pass
 * over the key dimension, without materializing the full attention matrix.
 * q [head_dim], keys [seq_len, head_dim], vals [seq_len, head_dim]
 * out [head_dim]. Uses online softmax (no O(seq_len²) scores buffer).
 * This is the key memory-saver for long sequences. */
void wubumm_fused_online_attention(const float *q,
                                   const float *keys,
                                   const float *vals,
                                   int seq_len, int head_dim,
                                   float scale, float *out);

/* Fused rotary embedding + QKV: applies rotary to q,k during the QKV
 * projection to avoid a separate pass. Wqkv is [3*out_dim, in_dim].
 * pos = position, inv_freq [rotary_dim/2]. */
void wubumm_fused_qkv_rotary_bf16(const uint16_t *Wqkv, const float *x,
                                  float *q, float *k, float *v,
                                  int out_dim, int in_dim,
                                  int rotary_dim, int pos,
                                  const float *inv_freq);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_FUSED_H */
