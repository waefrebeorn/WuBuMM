/* h3vk2_ubatch.h — chunked weight-upload batching for the Vulkan path.
 *
 * Split out of h3vk2_safetensors_v2.c (3,492-line monolith) on 2026-11-29.
 *
 * Why this exists (measured 2026-11-26): the FP32 weight path did 10 x (vkQueueSubmit + waitIdle)
 * per block and staged ~1.5 GB per block on the f16 checkpoint. Fence round-trips, not PCIe
 * bandwidth, were eating the block. Batch up to the cap per submit, flushing automatically so
 * staging never has to hold a whole block.
 *
 * The byte counter and the open/flush state live in an opaque struct: one instance per process,
 * created by the caller and threaded through, so nothing else can reset it mid-batch.
 */
#ifndef H3VK2_UBATCH_H
#define H3VK2_UBATCH_H

#include <stddef.h>
#include "wubumm_vk2.h"

typedef struct h3vk2_ubatch h3vk2_ubatch;

h3vk2_ubatch *h3vk2_ubatch_create(void);
void          h3vk2_ubatch_destroy(h3vk2_ubatch *ub);

void h3vk2_ub_begin(h3vk2_ubatch *ub, wubumm_vk_ctx_t *vk);
void h3vk2_ub_add(h3vk2_ubatch *ub, wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *b, const void *d, size_t sz);
void h3vk2_ub_add_off(h3vk2_ubatch *ub, wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *b, size_t off,
                      const void *d, size_t sz);
void h3vk2_ub_end(h3vk2_ubatch *ub, wubumm_vk_ctx_t *vk);

/* Total bytes actually handed to the upload path for the current block. The log line
 * "Uploading QKV: N bytes" is a FIXED string that does not reflect what is really staged, so the
 * volume has to be counted rather than read. */
double h3vk2_ub_bytes(const h3vk2_ubatch *ub);

/* Zero the counter (called once per block, after the per-block MB line is printed). */
void h3vk2_ub_reset_bytes(h3vk2_ubatch *ub);

#endif /* H3VK2_UBATCH_H */
