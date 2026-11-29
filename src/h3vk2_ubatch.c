/* h3vk2_ubatch.c — see h3vk2_ubatch.h. Split out of h3vk2_safetensors_v2.c. */
#include "h3vk2_ubatch.h"

#include <stdlib.h>

/* 768 MiB per submit: large enough that fence round-trips stop dominating a block, small enough that
 * the staged copy never has to hold a whole block. */
#define UB_CAP (768u << 20)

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
    /* reserve first: growing inside a recording batch would free the staging
     * VkBuffer that earlier vkCmdCopyBuffer calls already reference */
    wubumm_vk_upload_reserve(vk, (size_t)UB_CAP);
    wubumm_vk_upload_begin(vk);
    ub->used = 0; ub->count = 0; ub->open = 1;
}

void h3vk2_ub_add(h3vk2_ubatch *ub, wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *b,
                  const void *d, size_t sz) {
    ub->bytes += (double)sz;
    if (!ub->open) h3vk2_ub_begin(ub, vk);
    if (ub->count && ub->used + sz > UB_CAP) {
        wubumm_vk_upload_end(vk);
        h3vk2_ub_begin(ub, vk);
    }
    wubumm_vk_upload_add(vk, b, d, sz);
    ub->used += sz; ub->count++;
}

void h3vk2_ub_add_off(h3vk2_ubatch *ub, wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *b, size_t off,
                      const void *d, size_t sz) {
    ub->bytes += (double)sz;
    if (!ub->open) h3vk2_ub_begin(ub, vk);
    if (ub->count && ub->used + sz > UB_CAP) {
        wubumm_vk_upload_end(vk);
        h3vk2_ub_begin(ub, vk);
    }
    wubumm_vk_upload_add_off(vk, b, off, d, sz);
    ub->used += sz; ub->count++;
}

void h3vk2_ub_end(h3vk2_ubatch *ub, wubumm_vk_ctx_t *vk) {
    if (ub->open && ub->count) wubumm_vk_upload_end(vk);
    ub->open = 0; ub->count = 0; ub->used = 0;
}
