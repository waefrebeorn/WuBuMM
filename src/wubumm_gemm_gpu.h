/*
 * wubumm_gemm_gpu.h — one GPU GEMM path for every int8 weight matrix, so a linear layer never
 * waits on the CPU.
 *
 * The problem this fixes: int8 checkpoints are 385 MB per DiT block. Doing the dequant on the CPU
 * costs 113 ms/block before the arithmetic even starts, and doing the GEMM itself on the CPU costs
 * a further ~20 s/block at 5,104 tokens. Both are avoidable, because the device can widen the
 * weights itself (dequant_i8_f16, row-scaled) and run the matmul on tensor cores.
 *
 * Measured on this card (RTX 2080 SUPER, see knowledge/wubumm/FUSED_INT8_VS_F16_DECISION_2026-12-01.md):
 *   fused INT8 GEMM (gemm_i8_rb, dequant per FMA)   400-534 GFLOP/s
 *   f16 cooperative matrix (gemm_coopmat_v6)       3,424-9,275 GFLOP/s
 *   CPU q8 (vpmaddubsw, 12 threads)                     382 GFLOP/s
 *   CPU mr8 (AVX2, 12 threads)                          205 GFLOP/s
 * so the GPU path here is the f16 cooperative-matrix one: 10-45x the CPU, with a *smaller* error
 * (f16 has an 11-bit mantissa, int8 activations only 7 bits).
 *
 * What stays on the CPU: none of it, on the steady-state path. Weights cross PCIe once as INT8,
 * the widening happens on the device, and the widened mirror stays resident so an N-step model
 * forward pays for it once per block instead of once per step.
 *
 * Rotation contract: Comfy's convrot checkpoints store W with H(256) applied along K. Because
 * H is symmetric and orthogonal, y = x @ W_rot^T is computed exactly by rotating the ACTIVATION
 * instead ((x @ H) @ W_rot^T). This module runs the GEMM; it does not rotate. If the weights are
 * rotated, the caller rotates A first (h3vk2 does this in its activation path). Unrotated
 * weights (our own exports, synthetic test data) need nothing.
 */
#ifndef WUBUMM_GEMM_GPU_H
#define WUBUMM_GEMM_GPU_H

#include <stdint.h>
#include "wubumm_vk2.h"

#ifdef __cplusplus
extern "C" {
#endif

/* One weight matrix, resident on the device: the int8 master and its f16 mirror. */
typedef struct wubumm_gemm_w wubumm_gemm_w_t;

/* rows = N (output features), cols = K (input features). w_scale is per-row [rows] and is folded
 * into the f16 mirror by the dequant shader, so the GEMM epilogue stays trivial.
 * Returns NULL on allocation failure or if the device cannot hold the mirror. */
wubumm_gemm_w_t *wubumm_gemm_w_create(wubumm_vk_ctx_t *vk, const int8_t *w_i8, const float *w_scale,
                                      uint32_t rows, uint32_t cols);
void wubumm_gemm_w_free(wubumm_gemm_w_t *w);

/* C[n_tokens][rows] = A[n_tokens][cols] @ W[rows][cols]^T
 *   a_f32: host pointer, row-major [n_tokens][cols]
 *   c_f32: host pointer, row-major [n_tokens][rows]
 * Widens A on the device, pads the token count to the tensor-core tile (128) internally, and only
 * the real rows are copied back. Returns 0 on success, negative on device failure. */
int wubumm_gemm_gpu_run(wubumm_gemm_w_t *w, const float *a_f32, float *c_f32, uint32_t n_tokens);

/* Same product with the activation already on the device as f16 [n_tokens][cols] -- the form a
 * transformer actually has, so a block can chain GEMMs without a host round trip in between.
 * c_dev must be f32 [padded(M)][rows]; use wubumm_gemm_gpu_padded_m() to size it. */
int wubumm_gemm_gpu_run_dev(wubumm_gemm_w_t *w, wubumm_vk_buf_t *a_f16_dev,
                            wubumm_vk_buf_t *c_f32_dev, uint32_t n_tokens);

/* M rounded up to the 128-row tile this module pads to. */
uint32_t wubumm_gemm_gpu_padded_m(uint32_t n_tokens);

/* F32 -> F16 on the device, in place of a host widening pass. */
int wubumm_gemm_gpu_widen_a(wubumm_gemm_w_t *w, wubumm_vk_buf_t *dst_f16, const float *a_f32,
                            uint32_t n_tokens);

/* Diagnostics: micro-seconds spent inside the last run (device fan-out + readback excluded),
 * and the GFLOP/s of the last run computed from that number. */
double wubumm_gemm_gpu_last_ms(const wubumm_gemm_w_t *w);
double wubumm_gemm_gpu_last_gflops(const wubumm_gemm_w_t *w);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_GEMM_GPU_H */
