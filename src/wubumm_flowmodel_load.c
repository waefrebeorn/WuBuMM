/*
 * wubumm_flowmodel_load.c — Load Music3 flow-matching transformer weights.
 *
 * Reads F32 weights, converts per-block weights to BF16 for 2x memory savings
 * and faster inference (BF16 GEMM uses AVX2 with half memory traffic).
 */
#include "wubumm_flowmodel.h"
#include "wubumm_matmul.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 2048
#define IC 128
#define COND 2048
#define LAYERS 36
#define HEADS 32
#define HDIM 64
#define FF 8192
#define ROT 32
#define FOURIER 256

static float *load_bin(const char *dir, const char *name, size_t expected_n) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if ((size_t)sz != expected_n * sizeof(float)) {
        fprintf(stderr, "FAIL: %s size %ld != %zu\n", path, sz, expected_n * sizeof(float));
        fclose(f); return NULL;
    }
    float *buf = (float *)malloc(sz);
    if (!buf) { fclose(f); return NULL; }
    fread(buf, 1, sz, f);
    fclose(f);
    return buf;
}

wubumm_flowmodel_t *wubumm_flowmodel_load(const char *weight_dir, int max_len) {
    int concat = 2 * IC + COND; /* 2304 */

    /* Load structural weights (always F32) */
    float *pre_conv = load_bin(weight_dir, "preprocess_conv.bin", concat * concat);
    float *proj_in = load_bin(weight_dir, "proj_in.bin", D * concat);
    float *time_proj = load_bin(weight_dir, "time_proj.bin", FOURIER / 2);
    float *time_w1 = load_bin(weight_dir, "time_w1.bin", D * FOURIER);
    float *time_b1 = load_bin(weight_dir, "time_b1.bin", D);
    float *time_w2 = load_bin(weight_dir, "time_w2.bin", D * D);
    float *time_b2 = load_bin(weight_dir, "time_b2.bin", D);
    float *proj_out = load_bin(weight_dir, "proj_out.bin", IC * D);
    float *post_conv = load_bin(weight_dir, "postprocess_conv.bin", IC * IC);

    if (!pre_conv || !proj_in || !time_proj || !time_w1 || !time_b1 ||
        !time_w2 || !time_b2 || !proj_out || !post_conv) {
        fprintf(stderr, "FAIL: structural weights\n");
        return NULL;
    }

    /* Allocate BF16 block pointers — convert F32 to BF16 at load */
    uint16_t **blk = (uint16_t **)malloc(LAYERS * 6 * sizeof(uint16_t *));
    uint16_t **norms = (uint16_t **)malloc(LAYERS * 4 * sizeof(uint16_t *));
    uint16_t **fbias = (uint16_t **)malloc(LAYERS * 2 * sizeof(uint16_t *));

    for (int l = 0; l < LAYERS; l++) {
        char nm[256];
        float *buf;
        /* Q, K, V, Out: [d, d] each */
        snprintf(nm, sizeof(nm), "blk_%d_to_q.bin", l); buf = load_bin(weight_dir, nm, D*D);
        blk[l*6+0] = (uint16_t*)malloc((size_t)D*D*sizeof(uint16_t));
        wubumm_f32_to_bf16(buf, blk[l*6+0], (long)D*D); free(buf);
        snprintf(nm, sizeof(nm), "blk_%d_to_k.bin", l); buf = load_bin(weight_dir, nm, D*D);
        blk[l*6+1] = (uint16_t*)malloc((size_t)D*D*sizeof(uint16_t));
        wubumm_f32_to_bf16(buf, blk[l*6+1], (long)D*D); free(buf);
        snprintf(nm, sizeof(nm), "blk_%d_to_v.bin", l); buf = load_bin(weight_dir, nm, D*D);
        blk[l*6+2] = (uint16_t*)malloc((size_t)D*D*sizeof(uint16_t));
        wubumm_f32_to_bf16(buf, blk[l*6+2], (long)D*D); free(buf);
        snprintf(nm, sizeof(nm), "blk_%d_to_out_0.bin", l); buf = load_bin(weight_dir, nm, D*D);
        blk[l*6+3] = (uint16_t*)malloc((size_t)D*D*sizeof(uint16_t));
        wubumm_f32_to_bf16(buf, blk[l*6+3], (long)D*D); free(buf);
        /* FFN: [2*ff, d] and [d, ff] */
        snprintf(nm, sizeof(nm), "blk_%d_ff_in_w.bin", l); buf = load_bin(weight_dir, nm, 2*FF*D);
        blk[l*6+4] = (uint16_t*)malloc((size_t)2*FF*D*sizeof(uint16_t));
        wubumm_f32_to_bf16(buf, blk[l*6+4], (long)2*FF*D); free(buf);
        snprintf(nm, sizeof(nm), "blk_%d_ff_out_w.bin", l); buf = load_bin(weight_dir, nm, D*FF);
        blk[l*6+5] = (uint16_t*)malloc((size_t)D*FF*sizeof(uint16_t));
        wubumm_f32_to_bf16(buf, blk[l*6+5], (long)D*FF); free(buf);
        /* Norms: [d] each */
        snprintf(nm, sizeof(nm), "blk_%d_norm1_w.bin", l); buf = load_bin(weight_dir, nm, D);
        norms[l*4+0] = (uint16_t*)malloc((size_t)D*sizeof(uint16_t));
        wubumm_f32_to_bf16(buf, norms[l*4+0], (long)D); free(buf);
        snprintf(nm, sizeof(nm), "blk_%d_norm1_b.bin", l); buf = load_bin(weight_dir, nm, D);
        norms[l*4+1] = (uint16_t*)malloc((size_t)D*sizeof(uint16_t));
        wubumm_f32_to_bf16(buf, norms[l*4+1], (long)D); free(buf);
        snprintf(nm, sizeof(nm), "blk_%d_norm2_w.bin", l); buf = load_bin(weight_dir, nm, D);
        norms[l*4+2] = (uint16_t*)malloc((size_t)D*sizeof(uint16_t));
        wubumm_f32_to_bf16(buf, norms[l*4+2], (long)D); free(buf);
        snprintf(nm, sizeof(nm), "blk_%d_norm2_b.bin", l); buf = load_bin(weight_dir, nm, D);
        norms[l*4+3] = (uint16_t*)malloc((size_t)D*sizeof(uint16_t));
        wubumm_f32_to_bf16(buf, norms[l*4+3], (long)D); free(buf);
        /* Biases: [2*ff] and [d] */
        snprintf(nm, sizeof(nm), "blk_%d_ff_in_b.bin", l); buf = load_bin(weight_dir, nm, 2*FF);
        fbias[l*2+0] = (uint16_t*)malloc((size_t)2*FF*sizeof(uint16_t));
        wubumm_f32_to_bf16(buf, fbias[l*2+0], (long)2*FF); free(buf);
        snprintf(nm, sizeof(nm), "blk_%d_ff_out_b.bin", l); buf = load_bin(weight_dir, nm, D);
        fbias[l*2+1] = (uint16_t*)malloc((size_t)D*sizeof(uint16_t));
        wubumm_f32_to_bf16(buf, fbias[l*2+1], (long)D); free(buf);
    }

    return wubumm_flowmodel_init_bf16(IC, COND, D, LAYERS, HEADS, HDIM, FF, ROT, max_len,
        pre_conv, proj_in, time_w1, time_b1, time_w2, time_b2, time_proj,
        proj_out, post_conv, (const uint16_t **)blk, (const uint16_t **)norms, (const uint16_t **)fbias);
}
