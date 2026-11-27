/**
 * GEMM test with real weight data to match pipeline exactly.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_vk2.h"

#define NUM_PATCHES 784
#define H 5376
#define VIDEO_CH 96

int main() {
    printf("=== GEMM Test with Real Weight ===\n");

    wubumm_vk_ctx_t *vk = wubumm_vk2_create();

    size_t input_bytes = (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float);
    size_t weight_bytes = (size_t)H * VIDEO_CH * sizeof(float);
    size_t output_bytes = (size_t)NUM_PATCHES * H * sizeof(float);

    /* Load real weight */
    float *weight = (float*)malloc(weight_bytes);
    FILE *f = fopen("build/h3_q8_weights/video_patch_proj_weight.f32", "rb");
    if (!f) { printf("FAIL: no weight file\n"); return 1; }
    fread(weight, 1, weight_bytes, f);
    fclose(f);
    printf("Weight loaded: %zu bytes\n", weight_bytes);

    /* Create patches same as pipeline */
    float *input = (float*)malloc(input_bytes);
    srand(42);
    size_t latent_elems = 24 * 7 * 16 * 28;
    float *latent = (float*)malloc(latent_elems * sizeof(float));
    for (size_t i = 0; i < latent_elems; i++)
        latent[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    int pidx = 0;
    for (int t = 0; t < 7; t++)
        for (int h = 0; h < 16; h += 2)
            for (int w = 0; w < 28; w += 2) {
                int idx = 0;
                for (int c = 0; c < 24; c++)
                    for (int dh = 0; dh < 2; dh++)
                        for (int dw = 0; dw < 2; dw++)
                            input[pidx * VIDEO_CH + idx++] = latent[((size_t)c * 7 + t) * 16 * 28 + (h+dh) * 28 + (w+dw)];
                pidx++;
            }
    free(latent);
    printf("Patches created: %d\n", pidx);

    /* CPU reference for first few elements */
    float ref_00 = 0, ref_01 = 0, ref_10 = 0;
    for (int k = 0; k < VIDEO_CH; k++) {
        ref_00 += input[0 * VIDEO_CH + k] * weight[0 * VIDEO_CH + k];
        ref_01 += input[0 * VIDEO_CH + k] * weight[1 * VIDEO_CH + k];
        ref_10 += input[1 * VIDEO_CH + k] * weight[0 * VIDEO_CH + k];
    }
    printf("CPU ref: [0,0]=%.6f [0,1]=%.6f [1,0]=%.6f\n", ref_00, ref_01, ref_10);

    /* GPU */
    wubumm_vk_buf_t *gpu_input = wubumm_vk_buf_create(vk, input_bytes, 0);
    wubumm_vk_buf_t *gpu_weight = wubumm_vk_buf_create(vk, weight_bytes, 0);
    wubumm_vk_buf_t *gpu_output = wubumm_vk_buf_create(vk, output_bytes, 0);

    wubumm_vk_buf_upload(vk, gpu_input, input, input_bytes);
    wubumm_vk_buf_upload(vk, gpu_weight, weight, weight_bytes);

    uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)H, (uint32_t)VIDEO_CH, 0, 0, 0};
    wubumm_vk_buf_t *bufs[] = {gpu_input, gpu_weight, gpu_output};
    wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, NUM_PATCHES, H, 1);
    wubumm_vk_wait(vk);

    float *gpu_result = (float*)malloc(output_bytes);
    wubumm_vk_buf_download(vk, gpu_output, gpu_result, output_bytes);

    printf("GPU result: [0,0]=%.6f [0,1]=%.6f [1,0]=%.6f\n",
           gpu_result[0], gpu_result[1], gpu_result[H]);

    double max_diff = 0;
    int n = NUM_PATCHES * H;
    for (int i = 0; i < n; i++) {
        /* CPU ref */
        int row = i / H;
        int col = i % H;
        float ref_val = 0;
        for (int k = 0; k < VIDEO_CH; k++)
            ref_val += input[row * VIDEO_CH + k] * weight[col * VIDEO_CH + k];
        double d = fabs(gpu_result[i] - ref_val);
        if (d > max_diff) max_diff = d;
    }
    printf("Max diff: %.6f\n", max_diff);

    /* Cosine sim */
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; i++) {
        int row = i / H;
        int col = i % H;
        float ref_val = 0;
        for (int k = 0; k < VIDEO_CH; k++)
            ref_val += input[row * VIDEO_CH + k] * weight[col * VIDEO_CH + k];
        dot += gpu_result[i] * ref_val;
        na += gpu_result[i] * gpu_result[i];
        nb += ref_val * ref_val;
    }
    printf("Cosine sim: %.8f\n", dot / (sqrt(na) * sqrt(nb)));

    free(input); free(weight); free(gpu_result);
    wubumm_vk2_destroy(vk);
    return 0;
}
