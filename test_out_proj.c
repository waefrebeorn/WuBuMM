/**
 * Minimal test: output projection only
 * Tests shader 26 (gemm_i8_raw) with [784, 7168] x [5376, 7168]^T -> [784, 5376]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "wubumm_vk2.h"

#define NUM_PATCHES 784
#define H 5376
#define IH 7168

int main() {
    printf("=== Output Projection Test ===\n");

    wubumm_vk_ctx_t *vk = wubumm_vk2_create();

    size_t attn_bytes = (size_t)NUM_PATCHES * IH * sizeof(float);
    size_t out_weight_bytes = (size_t)H * IH;
    size_t out_bytes = (size_t)NUM_PATCHES * H * sizeof(float);

    /* Create test data */
    float *attn_out = (float*)malloc(attn_bytes);
    srand(42);
    for (int i = 0; i < NUM_PATCHES * IH; i++)
        attn_out[i] = (float)(rand() % 2000 - 1000) / 1000.0f;

    /* Load output weight */
    FILE *f = fopen("build/h3_q8_weights/block_0_out.i8", "rb");
    if (!f) { printf("FAIL: no weight file\n"); return 1; }
    uint8_t *out_weight = (uint8_t*)malloc(out_weight_bytes);
    fread(out_weight, 1, out_weight_bytes, f);
    fclose(f);

    /* CPU reference */
    printf("Computing CPU reference...\n");
    float *ref = (float*)malloc(out_bytes);
    for (int row = 0; row < NUM_PATCHES; row++) {
        for (int col = 0; col < H; col++) {
            float sum = 0;
            for (int k = 0; k < IH; k++) {
                int8_t w = (int8_t)out_weight[col * IH + k];
                sum += attn_out[row * IH + k] * (float)w;
            }
            ref[row * H + col] = sum;
        }
    }
    printf("CPU ref done: ref[0]=%.4f, ref[1]=%.4f\n", ref[0], ref[1]);

    /* GPU */
    wubumm_vk_buf_t *gpu_attn = wubumm_vk_buf_create(vk, attn_bytes, 0);
    wubumm_vk_buf_t *gpu_weight = wubumm_vk_buf_create(vk, out_weight_bytes, 1);
    wubumm_vk_buf_t *gpu_scale = wubumm_vk_buf_create(vk, H * 4, 1);
    wubumm_vk_buf_t *gpu_out = wubumm_vk_buf_create(vk, out_bytes, 0);

    wubumm_vk_buf_upload(vk, gpu_attn, attn_out, attn_bytes);
    wubumm_vk_buf_upload(vk, gpu_weight, out_weight, out_weight_bytes);
    /* Scale is ignored by shader 26, but we still need to provide it */
    float zero_scale[H];
    memset(zero_scale, 0, sizeof(zero_scale));
    wubumm_vk_buf_upload(vk, gpu_scale, zero_scale, sizeof(zero_scale));

    printf("Dispatching output projection (shader 26)...\n");
    int ret;
    {
        uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)H, (uint32_t)IH, 0, 0, 0};
        wubumm_vk_buf_t *bufs[] = {gpu_attn, gpu_weight, gpu_scale, gpu_out};
        ret = wubumm_vk_dispatch(vk, 26, bufs, 4, p, 6, NUM_PATCHES, H, 1);
    }
    printf("Dispatch returned: %d\n", ret);

    wubumm_vk_wait(vk);

    float *gpu_result = (float*)malloc(out_bytes);
    wubumm_vk_buf_download(vk, gpu_out, gpu_result, out_bytes);

    /* Compare */
    double max_diff = 0, dot = 0, na = 0, nb = 0;
    int n = NUM_PATCHES * H;
    for (int i = 0; i < n; i++) {
        double d = fabs(gpu_result[i] - ref[i]);
        if (d > max_diff) max_diff = d;
        dot += gpu_result[i] * ref[i];
        na += gpu_result[i] * gpu_result[i];
        nb += ref[i] * ref[i];
    }
    printf("\n=== Results ===\n");
    printf("Max diff: %.4f\n", max_diff);
    printf("Cosine sim: %.8f\n", dot / (sqrt(na) * sqrt(nb)));
    printf("gpu[0]=%.4f ref[0]=%.4f\n", gpu_result[0], ref[0]);
    printf("gpu[1]=%.4f ref[1]=%.4f\n", gpu_result[1], ref[1]);
    printf("gpu mean=%.4f std=%.4f\n", 0.0, 0.0);
    double gsum = 0, gsq = 0;
    for (int i = 0; i < n; i++) { gsum += gpu_result[i]; gsq += gpu_result[i] * gpu_result[i]; }
    printf("gpu mean=%.4f std=%.4f\n", gsum / n, sqrt(gsq / n - (gsum/n)*(gsum/n)));

    free(attn_out); free(out_weight); free(ref); free(gpu_result);
    wubumm_vk2_destroy(vk);
    return 0;
}
