/* wubumm_wcache.h - VRAM weight-slot cache: one allocation per block holding BOTH the INT8 source
 * and its expanded f16 form ("tiled over itself"), plus LRU replacement.
 *
 * Why one allocation holds both forms. Expanding row r of an [N][K] INT8 matrix writes f16 row r
 * at byte 2*r*K. Process rows in DESCENDING order and the only rows whose INT8 input that write can
 * reach are rows 2r and 2r+1, both already expanded. The single exception is row 0, whose write
 * spans rows 0 and 1 - row 0 is read into registers first and row 1 is already done. So the
 * expansion is safe in place, in one pass, with no bounce buffer:
 *
 *     slot layout, stride = 2 * int8_bytes:
 *       [0, int8_bytes)          INT8 source, as streamed from the checkpoint
 *       [int8_bytes, 2*int8)     f16 expansion, written descending, row r at int8_bytes + 2*r*K
 *
 * That is a 1.60x capacity multiplier over keeping a separate expansion buffer
 * (770 MB per block instead of 1155 MB, so 8 resident blocks in ~6.8 GB instead of 5), and the
 * expansion writes land on lines the GEMM reads next, so they are L2-resident rather than a DRAM
 * round trip.
 *
 * This module owns ONLY the policy - which block lives in which slot, and when to evict. It holds
 * no VkBuffer and makes no Vulkan call, so it is testable without a device; the caller maps slot
 * index to its own buffer and does the streaming and the dequant.
 *
 * C11, opaque struct, no globals, no allocation outside create/destroy.
 */
#ifndef WUBUMM_WCACHE_H
#define WUBUMM_WCACHE_H

#include <stddef.h>
#include <stdint.h>

typedef struct wubumm_wcache wubumm_wcache_t;

/* budget_bytes: how much VRAM the caller is willing to give up (probe it, do not hardcode).
 * int8_bytes_per_block: size of one block's INT8 weights, which sets the slot stride at 2x.
 * Returns NULL if not even one slot fits. */
wubumm_wcache_t *wubumm_wcache_create(uint64_t budget_bytes, uint64_t int8_bytes_per_block);
void wubumm_wcache_destroy(wubumm_wcache_t *c);

/* Ask for a slot holding `block`. *hit = 1 if the block was already resident (no work to do),
 * *hit = 0 if the caller must stream + expand into the returned slot (possibly evicting another).
 * Returns the slot index, always < wubumm_wcache_slots(). */
uint32_t wubumm_wcache_acquire(wubumm_wcache_t *c, uint32_t block, int *hit);

/* Slot geometry, for the caller building VkBuffer ranges. */
uint32_t wubumm_wcache_slots(const wubumm_wcache_t *c);
uint64_t wubumm_wcache_stride(const wubumm_wcache_t *c);      /* bytes per slot (2x int8) */
uint64_t wubumm_wcache_src_off(const wubumm_wcache_t *c, uint32_t slot);  /* INT8 form */
uint64_t wubumm_wcache_dst_off(const wubumm_wcache_t *c, uint32_t slot);  /* f16 form */

typedef struct {
    uint64_t hits, misses, evictions;
} wubumm_wcache_stats_t;
void wubumm_wcache_get_stats(const wubumm_wcache_t *c, wubumm_wcache_stats_t *out);

#endif /* WUBUMM_WCACHE_H */
