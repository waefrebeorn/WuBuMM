// test_dispatch_main.c — Test GPU dispatch with different shaders
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_vk2.h"

int main() {
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "Failed to create VK context\n"); return 1; }
    
    int N = 784;
    size_t q_size = (size_t)N * 7168 * sizeof(float);
    wubumm_vk_buf_t *gpu_q = wubumm_vk_buf_create(vk, q_size, 0);
    wubumm_vk_buf_t *gpu_k = wubumm_vk_buf_create(vk, q_size, 0);
    wubumm_vk_buf_t *gpu_cs = wubumm_vk_buf_create(vk, (size_t)N * 96 * sizeof(float), 0);
    
    // Fill Q with known values
    float *q_data = (float*)calloc(q_size, 1);
    for (int n = 0; n < N; n++)
        for (int i = 0; i < 7168; i++)
            q_data[n * 7168 + i] = (float)n;
    wubumm_vk_buf_upload(vk, gpu_q, q_data, q_size);
    
    // Fill cos_sin with identity
    float *cs_data = (float*)calloc(N * 96, sizeof(float));
    for (int n = 0; n < N; n++)
        for (int i = 0; i < 48; i++) {
            cs_data[n * 96 + i] = 1.0f;
            cs_data[n * 96 + 48 + i] = 0.0f;
        }
    wubumm_vk_buf_upload(vk, gpu_cs, cs_data, N * 96 * sizeof(float));
    
    uint32_t p[] = {(uint32_t)N, 56, 128, 48, 7168};
    wubumm_vk_buf_t *bufs[] = {gpu_q, gpu_k, gpu_cs};
    
    // Test shader 30 (2D dispatch, shared memory)
    fprintf(stderr, "Shader 30 (2D, shared mem):\n");
    wubumm_vk_dispatch(vk, 30, bufs, 3, p, 5, N, 56, 1);
    float *out_data = (float*)malloc(q_size);
    wubumm_vk_buf_download(vk, gpu_q, out_data, q_size);
    int proc = 0, unproc = 0;
    for (int n = 0; n < N; n++) {
        float expected = (n == 0) ? 0.0f : 1.0f;
        if (fabsf(out_data[n * 7168] - expected) < 0.01f) proc++;
        else unproc++;
    }
    fprintf(stderr, "  processed=%d, unprocessed=%d\n", proc, unproc);
    
    // Reset Q
    wubumm_vk_buf_upload(vk, gpu_q, q_data, q_size);
    
    // Test shader 32 (linear dispatch, shared memory)
    fprintf(stderr, "Shader 32 (linear, shared mem):\n");
    wubumm_vk_dispatch(vk, 32, bufs, 3, p, 5, N * 56, 1, 1);
    wubumm_vk_buf_download(vk, gpu_q, out_data, q_size);
    proc = 0; unproc = 0;
    for (int n = 0; n < N; n++) {
        float expected = (n == 0) ? 0.0f : 1.0f;
        if (fabsf(out_data[n * 7168] - expected) < 0.01f) proc++;
        else unproc++;
    }
    fprintf(stderr, "  processed=%d, unprocessed=%d\n", proc, unproc);
    
    // Reset Q
    wubumm_vk_buf_upload(vk, gpu_q, q_data, q_size);
    
    // Test shader 34 (scalar, no shared memory)
    fprintf(stderr, "Shader 34 (scalar, no shared mem):\n");
    wubumm_vk_dispatch(vk, 34, bufs, 3, p, 5, N * 56, 1, 1);
    wubumm_vk_buf_download(vk, gpu_q, out_data, q_size);
    proc = 0; unproc = 0;
    for (int n = 0; n < N; n++) {
        float expected = (n == 0) ? 0.0f : 1.0f;
        if (fabsf(out_data[n * 7168] - expected) < 0.01f) proc++;
        else unproc++;
    }
    fprintf(stderr, "  processed=%d, unprocessed=%d\n", proc, unproc);
    
    free(q_data);
    free(cs_data);
    free(out_data);
    wubumm_vk_buf_destroy(vk, gpu_q);
    wubumm_vk_buf_destroy(vk, gpu_k);
    wubumm_vk_buf_destroy(vk, gpu_cs);
    wubumm_vk2_destroy(vk);
    return 0;
}
