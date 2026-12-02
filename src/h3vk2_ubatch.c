/* h3vk2_ubatch.c — see h3vk2_ubatch.h. Split out of h3vk2_safetensors_v2.c. */
#include "h3vk2_ubatch.h"

#include <stdlib.h>

/* 768 MiB per submit: large enough that fence round-trips stop dominating a block, small enough that
 * the staged copy never has to hold a whole block. */
/* No byte budget is defined here on purpose. The staging capacity belongs to the Vulkan layer
 * (wubumm_vk_upload_capacity); a magic constant here silently disagreed with what was actually reserved. */

struct h3vk2_ubatch {
    size_t used;
    int open, count;
    double bytes;
};

h3vk2_ubatch *h3vk2_ubatch_create(void) {
    return (h3vk2_ubatch *)calloc(1, sizeof(h3vk2_ubatch));
}

void h3vk2_ubatch_destroy(h3vk2_ubatch *ub) { free(ub); }

double h3vk2_ub_bytes(const h3vk2_ubatch *ub) { return ub ? ub->bytes : 0.0; }

void h3vk2_ub_reset_bytes(h3vk2_ubatch *ub) { if (ub) ub->bytes = 0.0; }

void h3vk2_ub_begin(h3vk2_ubatch *ub, wubumm_vk_ctx_t *vk) {
    /* Capacity is the layer's, not a constant. If nothing is reserved yet the batch stays closed and the first
     * transfer sizes the reserve (see h3vk2_ub_add) -- growing inside a recording batch would free the staging
     * VkBuffer that earlier vkCmdCopyBuffer calls already reference. */
    if (wubumm_vk_upload_capacity() == 0) {
        ub->used = 0; ub->count = 0; ub->open = 0;
        return;
    }
    wubumm_vk_upload_begin(vk);
    ub->used = 0; ub->count = 0; ub->open = 1;
}

void h3vk2_ub_add(h3vk2_ubatch *ub, wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *b,
                  const void *d, size_t sz) {
    ub->bytes += (double)sz;
    if (!ub->open) {
        /* The first transfer sizes the staging buffer, so the reserve always equals a real requirement. */
        if (wubumm_vk_upload_capacity() < sz) wubumm_vk_upload_reserve(vk, sz);
        h3vk2_ub_begin(ub, vk);
    }
    if (ub->count && ub->used + sz > wubumm_vk_upload_capacity()) {
        wubumm_vk_upload_end(vk);
        h3vk2_ub_begin(ub, vk);
    }
    /* STAGED upload (r2x parity mode). The measured reason this exists: writing these weights through the
     * mapped BAR pointer streams 385 MB per block at 2.27 GB/s = 292 ms of host stall. A memcpy into the
     * host-visible/coherent/cached ring runs at 10.86 GB/s and vkCmdCopyBuffer then moves it device-side at
     * 13.12 GB/s on the copy engine, overlapped under the previous block's compute. Same bytes, fast source
     * and fast destination instead of a cold buffer through a narrow window. */
    if (wubumm_vk_r2x_mode == 1 && wubumm_vk_r2x_stage_add(b, 0, d, sz) == 0) {
        ub->used += sz; ub->count++;
        return;
    }
    wubumm_vk_upload_add(vk, b, d, sz);
    ub->used += sz; ub->count++;
}

void h3vk2_ub_add_off(h3vk2_ubatch *ub, wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *b, size_t off,
                      const void *d, size_t sz) {
    ub->bytes += (double)sz;
    if (!ub->open) {
        /* The first transfer sizes the staging buffer, so the reserve always equals a real requirement. */
        if (wubumm_vk_upload_capacity() < sz) wubumm_vk_upload_reserve(vk, sz);
        h3vk2_ub_begin(ub, vk);
    }
    if (ub->count && ub->used + sz > wubumm_vk_upload_capacity()) {
        wubumm_vk_upload_end(vk);
        h3vk2_ub_begin(ub, vk);
    }
    if (wubumm_vk_r2x_mode == 1 && wubumm_vk_r2x_stage_add(b, off, d, sz) == 0) {
        ub->used += sz; ub->count++;
        return;
    }
    wubumm_vk_upload_add_off(vk, b, off, d, sz);
    ub->used += sz; ub->count++;
}

void h3vk2_ub_end(h3vk2_ubatch *ub, wubumm_vk_ctx_t *vk) {
    if (ub->open && ub->count) wubumm_vk_upload_end(vk);
    ub->open = 0; ub->count = 0; ub->used = 0;
}
