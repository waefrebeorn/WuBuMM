/* h3vk2_wload.c — see h3vk2_wload.h. Split out of h3vk2_safetensors_v2.c. */
#include "h3vk2_wload.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubumm_convrot.h"

struct h3vk2_wload {
    wubumm_st_t *i8_store;
    int convrot;
};

h3vk2_wload *h3vk2_wload_create(wubumm_st_t *i8_store, int convrot) {
    h3vk2_wload *w = (h3vk2_wload *)calloc(1, sizeof *w);
    if (!w) return NULL;
    w->i8_store = i8_store;
    w->convrot = convrot;
    return w;
}

void h3vk2_wload_destroy(h3vk2_wload *w) { free(w); }

/* Float checkpoints (tools/export_checkpoint_f16.py) carry already dequantised, already un-rotated
 * weights, so the INT8+ConvRot path must be skipped entirely: the C un-rotation disagrees with the
 * reference dequant (block-0 qkv cos 0.785), which showed up as an attention output at ~0.5x the
 * vendor's magnitude. */
int h3vk2_wload_is_i8(wubumm_st_t *st, const char *name) {
    const st_tensor_info_t *ti = wubumm_st_find(st, name);
    if (!ti) return 0;
    /* U8 counts. Comfy's int8 packing stores quantised weights as UNSIGNED bytes with a per-row
     * scale (the signed value is recovered by the dequant's sign extension). Accepting only I8 made
     * every U8 checkpoint take the DENSE path, where the bytes were read as f16 -- measured as
     * cos 0.59 and, on the i8 checkpoint, a stall at block 1. That was the whole "int8 is broken". */
    return ti->dtype == ST_DTYPE_I8 || ti->dtype == ST_DTYPE_U8;
}

int h3vk2_wload_float_matrix(wubumm_st_t *st, const char *name, float *dst, int64_t rows, int64_t cols) {
    int64_t cnt = 0;
    float *w = wubumm_st_get_f32(st, name, &cnt);
    if (!w || cnt != rows * cols) {
        fprintf(stderr, "FAIL: %s float load (got %lld want %lld)\n", name, (long long)cnt, (long long)(rows * cols));
        free(w);
        return -1;
    }
    memcpy(dst, w, sizeof(float) * (size_t)cnt);
    free(w);
    return 0;
}

int h3vk2_wload_i8(wubumm_st_t *st, const char *name, uint8_t *dst, int64_t count) {
    const st_tensor_info_t *ti = wubumm_st_find(st, name);
    if (!ti) { fprintf(stderr, "FAIL: tensor not found: %s\n", name); return -1; }
    if (ti->dtype != ST_DTYPE_I8) { fprintf(stderr, "FAIL: %s is not I8 (dtype=%d)\n", name, ti->dtype); return -2; }
    int64_t n = ti->size;
    if (n < count) { fprintf(stderr, "FAIL: %s size %lld < %lld\n", name, (long long)n, (long long)count); return -3; }
    const uint8_t *src = st->data + st->data_offset + ti->offset;
    /* Reading through the mapping is PAGE-FAULT bound, not memcpy bound: one memcpy faults one page
     * at a time and this disk delivers 2.2 GB/s that way (qkv 115.6 MB in 52 ms), while several
     * threads faulting disjoint ranges reach 5.75 GB/s (tools/bench_mmap_read.c). Faults on
     * disjoint ranges are independent, so striping the copy is safe and keeps the destination
     * byte-identical. H3_WLOAD_PF=<n> sets the stripe count; 1 restores the old serial copy. */
    const char *pfe = getenv("H3_WLOAD_PF");
    int nt = pfe ? atoi(pfe) : 4;   /* 4 measured best: pf4 beat serial 3/3 by ~755 ms, pf16 regressed */
    if (nt <= 1 || count < (1 << 20)) { memcpy(dst, src, (size_t)count); return 0; }
    int c;   /* MSVC OpenMP 2.0: the induction variable must be declared outside the pragma (C3015) */
    #pragma omp parallel for schedule(static) num_threads(nt)
    for (c = 0; c < nt; c++) {
        int64_t lo = (count * (int64_t)c) / nt;
        int64_t hi = (count * (int64_t)(c + 1)) / nt;
        if (hi > lo) memcpy(dst + lo, src + lo, (size_t)(hi - lo));
    }
    return 0;
}

float *h3vk2_wload_f32(wubumm_st_t *st, const char *name, int64_t expected_count) {
    int64_t count;
    float *data = wubumm_st_get_f32(st, name, &count);
    if (!data) { fprintf(stderr, "FAIL: cannot load %s\n", name); return NULL; }
    if (count < expected_count) {
        fprintf(stderr, "FAIL: %s count %lld < expected %lld\n", name, (long long)count, (long long)expected_count);
        free(data); return NULL;
    }
    return data;
}

int h3vk2_wload_f32_direct(wubumm_st_t *st, const char *name, float *dst, int64_t count) {
    /* Dtype-tolerant on purpose. A checkpoint's AdaLN projection is stored F16 while its bias is
     * F32; the merged pi-H3 builds store both F16. Demanding F32 at the call site made block 0
     * fail with rc=-2 on any checkpoint that was not in the one layout the fork was written
     * against, and the engine then carried on and wrote garbage. Convert here, in the single
     * owner of the load, instead of teaching every caller about storage dtype. */
    const st_tensor_info_t *ti = wubumm_st_find(st, name);
    if (!ti) { fprintf(stderr, "FAIL: tensor not found: %s\n", name); return -1; }
    switch (ti->dtype) {
        case ST_DTYPE_F32:  return wubumm_st_get_f32_direct(st, name, dst, count);
        case ST_DTYPE_F16:  return wubumm_st_get_f16_as_f32(st, name, dst, count);
        case ST_DTYPE_BF16: return wubumm_st_get_bf16_as_f32(st, name, dst, count);
        default:
            fprintf(stderr, "FAIL: %s has dtype %d, cannot widen to f32\n", name, ti->dtype);
            return -2;
    }
}

int h3vk2_wload_bf16_f32(wubumm_st_t *st, const char *name, float *dst, int64_t count) {
    int rc = wubumm_st_get_bf16_as_f32(st, name, dst, count);
    if (rc < 0) { fprintf(stderr, "FAIL: load %s (rc=%d)\n", name, rc); return rc; }
    return 0;
}

wubumm_st_t *h3vk2_wload_pick(h3vk2_wload *w, wubumm_st_t *base, const char *name) {
    if (w && w->i8_store && h3vk2_wload_is_i8(w->i8_store, name)) return w->i8_store;
    return base;
}

void h3vk2_wload_dequant_rows(h3vk2_wload *w, float *dst, const int8_t *src, const float *scale,
                              int rows, int cols) {
    int row;
    #pragma omp parallel for schedule(static)
    for (row = 0; row < rows; row++) {
        const float s = scale[row];
        const int8_t *sr = src + (size_t)row * cols;
        float *dr = dst + (size_t)row * cols;
        /* col MUST be declared inside the region. Declared outside, it is a SHARED variable, so
         * every thread increments the same counter in its inner loop: each row gets written
         * partially and by whichever thread happened to hold the counter, leaving the rest of the
         * row untouched. That made the dequantised matrices differ on every run (-216, -542, -654,
         * -323, +54 for the same block-0 qkv) while the int8 bytes and scales both verified
         * exactly - the giveaway that the fault was in the write, not the data. Declaring it here
         * makes it private per iteration. */
        for (int col = 0; col < cols; col++) dr[col] = (float)sr[col] * s;
    }
    if (w && w->convrot) wubumm_convrot_rotate_rows(dst, rows, cols);
}
