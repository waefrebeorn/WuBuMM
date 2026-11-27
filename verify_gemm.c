/* verify_gemm.c — Compare C11 INT8 GEMM (raw, no scale) against PyTorch reference */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "wubumm_vk2.h"

#define H 5376
#define IH 7168

int main() {
    printf("=== INT8 Raw GEMM Verification ===\n");
    
    /* Load test input [4, 5376] */
    FILE *f = fopen("build/verify_input.npy", "rb");
    fseek(f, 128, SEEK_SET);
    float input[4 * H];
    fread(input, sizeof(float), 4 * H, f);
    fclose(f);
    
    /* Load reference output [4, 7168] from correct computation */
    f = fopen("build/verify_ref_qkv_correct.npy", "rb");
    fseek(f, 128, SEEK_SET);
    float ref[4 * IH];
    fread(ref, sizeof(float), 4 * IH, f);
    fclose(f);
    
    printf("Ref: [4, %d], [0,0:4] = %.4f %.4f %.4f %.4f\n", IH, ref[0], ref[1], ref[2], ref[3]);
    
    /* Load packed INT8 weight */
    size_t w_num = (size_t)IH * H;
    size_t w_packed = (w_num + 3) / 4;
    uint32_t *wq = (uint32_t*)malloc(w_packed * sizeof(uint32_t));
    f = fopen("build/verify_q.i8", "rb");
    fread(wq, sizeof(uint32_t), w_packed, f);
    fclose(f);
    
    /* Load scales (ignored for raw GEMM) */
    float *ws = (float*)malloc(IH * sizeof(float));
    f = fopen("build/verify_q.scale", "rb");
    fread(ws, sizeof(float), IH, f);
    fclose(f);
    
    /* Create Vulkan context */
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    
    /* Upload to GPU */
    wubumm_vk_buf_t *gpu_in = wubumm_vk_buf_create(vk, 4 * H * 4, 0);
    wubumm_vk_buf_t *gpu_w = wubumm_vk_buf_create(vk, w_packed * 4, 1);
    wubumm_vk_buf_t *gpu_s = wubumm_vk_buf_create(vk, IH * 4, 1);
    wubumm_vk_buf_t *gpu_out = wubumm_vk_buf_create(vk, 4 * IH * 4, 0);
    
    wubumm_vk_buf_upload(vk, gpu_in, input, 4 * H * 4);
    wubumm_vk_buf_upload(vk, gpu_w, wq, w_packed * 4);
    wubumm_vk_buf_upload(vk, gpu_s, ws, IH * 4);
    
    /* Dispatch INT8 Raw GEMM: C[4, 7168] = A[4, 5376] * float(B[7168, 5376]) */
    uint32_t p[] = {4, IH, H, 0, 0, 0};
    wubumm_vk_buf_t *bufs[] = {gpu_in, gpu_w, gpu_s, gpu_out};
    wubumm_vk_dispatch(vk, 26, bufs, 4, p, 6, 4, IH, 1);
    
    /* Download result */
    float *result = (float*)malloc(4 * IH * sizeof(float));
    wubumm_vk_buf_download(vk, gpu_out, result, 4 * IH * 4);
    
    /* Compare */
    double max_diff = 0, sum_diff = 0;
    double dot_ref = 0, dot_res = 0, dot_cross = 0;
    for (int i = 0; i < 4 * IH; i++) {
        double d = fabs(result[i] - ref[i]);
        if (d > max_diff) max_diff = d;
        sum_diff += d;
        dot_ref += ref[i] * ref[i];
        dot_res += result[i] * result[i];
        dot_cross += ref[i] * result[i];
    }
    double cos_sim = dot_cross / (sqrt(dot_ref) * sqrt(dot_res));
    
    printf("\nResults:\n");
    printf("  C11 [0,0:4] = %.4f %.4f %.4f %.4f\n", result[0], result[1], result[2], result[3]);
    printf("  Ref [0,0:4] = %.4f %.4f %.4f %.4f\n", ref[0], ref[1], ref[2], ref[3]);
    printf("  Max diff: %.6f\n", max_diff);
    printf("  Mean diff: %.6f\n", sum_diff / (4 * IH));
    printf("  Cosine similarity: %.8f\n", cos_sim);
    
    free(wq); free(ws); free(result);
    return 0;
}
