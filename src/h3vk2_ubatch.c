/* h3vk2_ubatch.c — see h3vk2_ubatch.h. Split out of h3vk2_safetensors_v2.c. */
#include "h3vk2_ubatch.h"

#include <stdio.h>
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

/* Time every staged copy that passes through this file, whatever tensor it belongs to. The i4c
 * counters only cover the int4 GEMM weights, which explained ~40% of load+upload; this covers the rest. */
#ifdef _WIN32
#include <windows.h>
static double ub_now(void) {
    static LARGE_INTEGER f; if (!f.QuadPart) QueryPerformanceFrequency(&f);
    LARGE_INTEGER c; QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
extern double h3_now_s(void);
static double ub_now(void) { return h3_now_s(); }
#endif
static double g_ubadd_ms = 0.0, g_ubadd_bytes = 0.0;
static double g_ubadd_calls = 0.0, g_ubadd_small = 0.0, g_ubadd_smallbytes = 0.0, g_ubadd_max = 0.0;
double h3vk2_ubadd_ms(void)    { return g_ubadd_ms; }
double h3vk2_ubadd_bytes(void) { return g_ubadd_bytes; }
double h3vk2_ubadd_calls(void)      { return g_ubadd_calls; }
double h3vk2_ubadd_small(void)      { return g_ubadd_small; }
double h3vk2_ubadd_smallbytes(void) { return g_ubadd_smallbytes; }
double h3vk2_ubadd_max(void)        { return g_ubadd_max; }

void h3vk2_ub_add(h3vk2_ubatch *ub, wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *b,
                      const void *d, size_t sz) {
    double _t0 = ub_now();
    if (!d || !sz) {
        fprintf(stderr, "UB: refusing NULL/empty upload to buffer %p (size=%zu)\n", (void *)b, sz);
        return;
    }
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
        g_ubadd_ms += (ub_now() - _t0) * 1000.0; g_ubadd_bytes += (double)sz;
        g_ubadd_calls += 1.0;
        if (sz < 65536) { g_ubadd_small += 1.0; g_ubadd_smallbytes += (double)sz; }
        if ((double)sz > g_ubadd_max) g_ubadd_max = (double)sz;
        return;
    }
    wubumm_vk_upload_add(vk, b, d, sz);
    ub->used += sz; ub->count++;
    g_ubadd_ms += (ub_now() - _t0) * 1000.0; g_ubadd_bytes += (double)sz;
    g_ubadd_calls += 1.0;
    if (sz < 65536) { g_ubadd_small += 1.0; g_ubadd_smallbytes += (double)sz; }
    if ((double)sz > g_ubadd_max) g_ubadd_max = (double)sz;
}

void h3vk2_ub_add_off(h3vk2_ubatch *ub, wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *b, size_t off,
                      const void *d, size_t sz) {
    /* A NULL source here used to reach memcpy and kill the process inside the staging thread, with
     * no line number and no message. Fail loud and skip instead: every caller passes a stack or
     * heap array that is either alive or has been freed by a documented fast path. */
    if (!d || !sz) {
        fprintf(stderr, "UB: refusing NULL/empty upload to buffer %p (off=%zu size=%zu)\n",
                (void *)b, off, sz);
        return;
    }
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
