/**
 * Minimal GEMM test: [784, 96] x [5376, 96]^T -> [784, 5376]
 * Tests the exact same dimensions as video_patch_proj.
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
    printf("=== Minimal GEMM Test: [%d,%d] x [%d,%d]^T ===\n", NUM_PATCHES, VIDEO_CH, H, VIDEO_CH);

    wubumm_vk_ctx_t *vk = wubumm_vk2_create();

    size_t input_bytes = (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float);
    size_t weight_bytes = (size_t)H * VIDEO_CH * sizeof(float);
    size_t output_bytes = (size_t)NUM_PATCHES * H * sizeof(float);

    printf("Input: %zu bytes, Weight: %zu bytes, Output: %zu bytes\n", input_bytes, weight_bytes, output_bytes);

    /* Create test data */
    float *input = (float*)malloc(input_bytes);
    float *weight = (float*)malloc(weight_bytes);

    srand(42);
    for (int i = 0; i < NUM_PATCHES * VIDEO_CH; i++)
        input[i] = (float)(rand() % 2000 - 1000) / 1000.0f;

    for (int i = 0; i < H * VIDEO_CH; i++)
        weight[i] = (float)(rand() % 2000 - 1000) / 1000.0f;

    /* CPU reference */
    printf("Computing CPU reference...\n");
    float *ref = (float*)malloc(output_bytes);
    for (int row = 0; row < NUM_PATCHES; row++) {
        for (int col = 0; col < H; col++) {
            float sum = 0;
            for (int k = 0; k < VIDEO_CH; k++)
                sum += input[row * VIDEO_CH + k] * weight[col * VIDEO_CH + k];
            ref[row * H + col] = sum;
        }
    }
    printf("CPU reference done: ref[0]=%.6f, ref[1]=%.6f\n", ref[0], ref[1]);

    /* GPU GEMM using shader 20 (gemm_simple) */
    printf("Uploading to GPU...\n");
    wubumm_vk_buf_t *gpu_input = wubumm_vk_buf_create(vk, input_bytes, 0);
    wubumm_vk_buf_t *gpu_weight = wubumm_vk_buf_create(vk, weight_bytes, 0);
    wubumm_vk_buf_t *gpu_output = wubumm_vk_buf_create(vk, output_bytes, 0);

    wubumm_vk_buf_upload(vk, gpu_input, input, input_bytes);
    wubumm_vk_buf_upload(vk, gpu_weight, weight, weight_bytes);

    printf("Dispatching GEMM (shader 20)...\n");
    uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)H, (uint32_t)VIDEO_CH, 0, 0, 0};
    wubumm_vk_buf_t *bufs[] = {gpu_input, gpu_weight, gpu_output};
    wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, NUM_PATCHES, H, 1);

    wubumm_vk_wait(vk);

    printf("Downloading result...\n");
    float *gpu_result = (float*)malloc(output_bytes);
    wubumm_vk_buf_download(vk, gpu_output, gpu_result, output_bytes);

    /* Compare */
    double max_diff = 0, sum_diff = 0;
    double dot = 0, norm_a = 0, norm_b = 0;
    int n = NUM_PATCHES * H;
    for (int i = 0; i < n; i++) {
        double d = fabs(gpu_result[i] - ref[i]);
        if (d > max_diff) max_diff = d;
        sum_diff += d;
        dot += (double)gpu_result[i] * ref[i];
        norm_a += (double)gpu_result[i] * gpu_result[i];
        norm_b += (double)ref[i] * ref[i];
    }
    double cos_sim = dot / (sqrt(norm_a) * sqrt(norm_b));

    printf("\n=== Results ===\n");
    printf("Max diff: %.6f\n", max_diff);
    printf("Mean diff: %.6f\n", sum_diff / n);
    printf("Cosine sim: %.8f\n", cos_sim);
    printf("gpu_result[0]=%.6f ref[0]=%.6f\n", gpu_result[0], ref[0]);
    printf("gpu_result[1]=%.6f ref[1]=%.6f\n", gpu_result[1], ref[1]);

    /* Check if rows are permuted */
    printf("\nChecking for row permutation...\n");
    int matches = 0;
    for (int row = 0; row < NUM_PATCHES; row++) {
        double dot_row = 0, norm_row = 0, norm_ref = 0;
        for (int col = 0; col < H; col++) {
            dot_row += (double)gpu_result[row * H + col] * ref[row * H + col];
            norm_row += (double)gpu_result[row * H + col] * gpu_result[row * H + col];
            norm_ref += (double)ref[row * H + col] * ref[row * H + col];
        }
        double sim_row = dot_row / (sqrt(norm_row) * sqrt(norm_ref));
        if (sim_row > 0.99) matches++;
    }
    printf("Rows matching same-index ref: %d / %d\n", matches, NUM_PATCHES);

    /* Check first 10 rows against ALL ref rows for permutation */
    printf("\nFirst 5 rows best match:\n");
    for (int row = 0; row < 5; row++) {
        double best_sim = -1;
        int best_j = -1;
        for (int j = 0; j < NUM_PATCHES; j++) {
            double dot_r = 0, norm_r = 0, norm_j = 0;
            for (int col = 0; col < H; col++) {
                dot_r += (double)gpu_result[row * H + col] * ref[j * H + col];
                norm_r += (double)gpu_result[row * H + col] * gpu_result[row * H + col];
                norm_j += (double)ref[j * H + col] * ref[j * H + col];
            }
            double sim = dot_r / (sqrt(norm_r) * sqrt(norm_j));
            if (sim > best_sim) { best_sim = sim; best_j = j; }
        }
        printf("  GPU row %d -> Ref row %d (cos_sim=%.6f)\n", row, best_j, best_sim);
    }

    free(input); free(weight); free(ref); free(gpu_result);
    wubumm_vk2_destroy(vk);
    return 0;
}
