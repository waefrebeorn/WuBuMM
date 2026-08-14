/*
 * wubumm_repack.h — WuBuMM engine: weight repacking for cache-friendly GEMM.
 *
 * At load time, repack BF16 weights into a cache-optimized layout:
 *   - Blocked/tiled layout for L1/L2 cache residency
 *   - 64-byte aligned rows for cache-line efficiency
 *   - Optional: transpose for column-access patterns (attention)
 *
 * This is a one-time cost at load, zero cost during inference.
 * The repacked layout lets the gemv inner loop read weights sequentially
 * with no cache-line splits and full prefetch utilization.
 *
 * Pure C11, self-contained.
 */
#ifndef WUBUMM_REPACK_H
#define WUBUMM_REPACK_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Repack BF16 weights [M, K] row-major into a cache-blocked layout.
 * Returns malloc'd buffer of repacked weights (64-byte aligned).
 * Caller owns the memory. */
uint16_t *wubumm_repack_bf16(const float *src, int M, int K);

/* Repack F32 weights [M, K] into BF16 blocked layout.
 * Converts to BF16 AND repacks in one pass. */
uint16_t *wubumm_repack_f32_to_bf16(const float *src, int M, int K);

/* Get the recommended block size for M dimension (cache-aware). */
int wubumm_repack_block_m(void);

/* Get the recommended block size for K dimension (cache-aware). */
int wubumm_repack_block_k(void);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_REPACK_H */
