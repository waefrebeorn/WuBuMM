/* test_gemm2.c — Test GEMM with larger dimensions */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_vk2.h"

int main() {
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "No Vulkan\n"); return 1; }

    int M = 4, N = 8, K = 16;

    float A[64], B[128], C[32];
    for (int i = 0; i < M*K; i++) A[i] = (float)(i % 7) * 0.1f;
    for (int i = 0; i < N*K; i++) B[i] = (float)(i % 5) * 0.2f;
    memset(C, 0, sizeof(C));

    /* Expected: C[i,j] = sum_k A[i,k] * B[j,k] */
    float expected[32];
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float sum = 0;
            for (int k = 0; k < K; k++)
                sum += A[i*K+k] * B[j*K+k];
            expected[i*N+j] = sum;
        }

    wubumm_vk_buf_t *gpu_A = wubumm_vk_buf_create(vk, sizeof(A), 0);
    wubumm_vk_buf_t *gpu_B = wubumm_vk_buf_create(vk, sizeof(B), 0);
    wubumm_vk_buf_t *gpu_C = wubumm_vk_buf_create(vk, sizeof(C), 0);

    wubumm_vk_buf_upload(vk, gpu_A, A, sizeof(A));
    wubumm_vk_buf_upload(vk, gpu_B, B, sizeof(B));
    wubumm_vk_buf_upload(vk, gpu_C, C, sizeof(C));

    uint32_t p[] = {(uint32_t)M, (uint32_t)N, (uint32_t)K, 0, 0, 0};
    wubumm_vk_buf_t *bufs[] = {gpu_A, gpu_B, gpu_C};
    wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, M, N, 1);

    wubumm_vk_buf_download(vk, gpu_C, C, sizeof(C));
    wubumm_vk_wait(vk);

    int errors = 0;
    for (int i = 0; i < M*N; i++) {
        float diff = fabsf(C[i] - expected[i]);
        if (diff > 0.001f) {
            if (errors < 5)
                printf("  C[%d]: got %.4f, expected %.4f, diff %.4f\n", i, C[i], expected[i], diff);
            errors++;
        }
    }

    if (errors == 0)
        printf("PASS: All %d values match (M=%d, N=%d, K=%d)\n", M*N, M, N, K);
    else
        printf("FAIL: %d/%d values wrong\n", errors, M*N);

    /* Now test with dimensions closer to the DiT */
    printf("\nTesting with M=784, N=21504, K=5376 (DiT QKV dimensions)...\n");
    printf("  (Skipping actual test - too large for quick test)\n");
    printf("  The issue must be in the descriptor set binding or buffer management.\n");

    wubumm_vk2_destroy(vk);
    return errors > 0 ? 1 : 0;
}
