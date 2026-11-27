
#include <stdio.h>
#include <stdlib.h>
#include "wubumm_vk2.h"

int main() {
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) return 1;
    
    // Test at actual DiT dimensions
    int M = 8, N = 7168, K = 5376;
    size_t a_sz = (size_t)M * K * sizeof(float);
    size_t b_sz = (size_t)N * K * sizeof(float);
    size_t c_sz = (size_t)M * N * sizeof(float);
    
    // Allocate and fill with known pattern
    float *A = (float*)malloc(a_sz);
    float *B = (float*)malloc(b_sz);
    float *C = (float*)malloc(c_sz);
    
    for (int i = 0; i < M*K; i++) A[i] = (float)((i % 100) - 50) / 50.0f;
    for (int i = 0; i < N*K; i++) B[i] = (float)((i % 100) - 50) / 50.0f;
    
    wubumm_vk_buf_t *buf_a = wubumm_vk_buf_create(vk, a_sz, 0);
    wubumm_vk_buf_t *buf_b = wubumm_vk_buf_create(vk, b_sz, 0);
    wubumm_vk_buf_t *buf_c = wubumm_vk_buf_create(vk, c_sz, 0);
    
    if (!buf_a || !buf_b || !buf_c) {
        fprintf(stderr, "FAIL: buffer alloc\n");
        return 1;
    }
    
    fprintf(stderr, "Uploading A (%.1f MB)...\n", a_sz/1e6); fflush(stderr);
    wubumm_vk_buf_upload(vk, buf_a, A, a_sz);
    fprintf(stderr, "Uploading B (%.1f MB)...\n", b_sz/1e6); fflush(stderr);
    wubumm_vk_buf_upload(vk, buf_b, B, b_sz);
    fprintf(stderr, "Uploads done\n"); fflush(stderr);
    
    // Simple GEMM (shader 20): dispatch (M, N, 1)
    uint32_t p[] = {M, N, K, 0, 0, 0};
    wubumm_vk_buf_t *bufs[] = {buf_a, buf_b, buf_c};
    fprintf(stderr, "Dispatching GEMM (%d x %d)...\n", M, N); fflush(stderr);
    int ret = wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, M, N, 1);
    fprintf(stderr, "dispatch ret=%d\n", ret);
    
    wubumm_vk_buf_download(vk, buf_c, C, c_sz);
    
    // Check each row
    for (int i = 0; i < M; i++) {
        double sum = 0;
        int nz = 0;
        for (int j = 0; j < N; j++) {
            float v = C[(size_t)i * N + j];
            if (v != 0.0f) nz++;
            sum += v;
        }
        // CPU reference for first few elements
        double ref = 0;
        for (int k = 0; k < K; k++) ref += A[i*K+k] * B[0+k];
        fprintf(stderr, "Row %d: non-zero=%d/%d sum=%.2f C[0]=%.4f ref=%.4f\n",
            i, nz, N, sum, C[i*N], ref);
    }
    
    free(A); free(B); free(C);
    wubumm_vk2_destroy(vk);
    return 0;
}
