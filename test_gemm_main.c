// test_gemm_main.c — Test tiled GEMM shader
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_vk2.h"

int main() {
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "Failed to create VK context\n"); return 1; }
    
    // Test: C[M,N] = A[M,K] * B[N,K]
    // M=64, N=64, K=128
    uint32_t M = 64, N = 64, K = 128;
    size_t a_size = M * K * sizeof(float);
    size_t b_size = N * K * sizeof(float);
    size_t c_size = M * N * sizeof(float);
    
    wubumm_vk_buf_t *gpu_a = wubumm_vk_buf_create(vk, a_size, 0);
    wubumm_vk_buf_t *gpu_b = wubumm_vk_buf_create(vk, b_size, 0);
    wubumm_vk_buf_t *gpu_c = wubumm_vk_buf_create(vk, c_size, 0);
    
    // Fill A and B with known values
    float *a_data = (float*)malloc(a_size);
    float *b_data = (float*)malloc(b_size);
    for (int i = 0; i < (int)(M*K); i++) a_data[i] = (float)(i % 7) * 0.1f;
    for (int i = 0; i < (int)(N*K); i++) b_data[i] = (float)(i % 5) * 0.2f;
    
    wubumm_vk_buf_upload(vk, gpu_a, a_data, a_size);
    wubumm_vk_buf_upload(vk, gpu_b, b_data, b_size);
    
    // Dispatch tiled GEMM (shader ID 35)
    uint32_t p[] = {M, N, K, 0, 0, 0};
    wubumm_vk_buf_t *bufs[] = {gpu_a, gpu_b, gpu_c};
    
    // Grid: ceil(N/64) x ceil(M/64)
    uint32_t gx = (N + 63) / 64;
    uint32_t gy = (M + 63) / 64;
    fprintf(stderr, "Dispatching tiled GEMM (%dx%dx%d), grid=(%d,%d)...\n", M, N, K, gx, gy);
    
    int ret = wubumm_vk_dispatch(vk, 33, bufs, 3, p, 6, gx, gy, 1);
    fprintf(stderr, "Dispatch returned %d\n", ret);
    
    // Read back
    float *c_data = (float*)malloc(c_size);
    wubumm_vk_buf_download(vk, gpu_c, c_data, c_size);
    
    // Compute reference
    float *c_ref = (float*)calloc(c_size, 1);
    for (int i = 0; i < (int)M; i++)
        for (int j = 0; j < (int)N; j++)
            for (int k = 0; k < (int)K; k++)
                c_ref[i * N + j] += a_data[i * K + k] * b_data[j * K + k];
    
    // Compare
    float max_diff = 0;
    for (int i = 0; i < (int)(M*N); i++) {
        float diff = fabsf(c_data[i] - c_ref[i]);
        if (diff > max_diff) max_diff = diff;
    }
    fprintf(stderr, "Max diff: %e\n", max_diff);
    fprintf(stderr, "C[0] = %.6f (expected %.6f)\n", c_data[0], c_ref[0]);
    
    free(a_data); free(b_data); free(c_data); free(c_ref);
    wubumm_vk_buf_destroy(vk, gpu_a);
    wubumm_vk_buf_destroy(vk, gpu_b);
    wubumm_vk_buf_destroy(vk, gpu_c);
    wubumm_vk2_destroy(vk);
    return 0;
}
