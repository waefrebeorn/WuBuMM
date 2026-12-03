#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_vk2.h"

int main() {
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "VK create failed\n"); return 1; }

    // Tiny GEMM test: C[2,4] = A[2,3] * B[4,3]
    // A = [[1,2,3],[4,5,6]]
    // B = [[1,0,0],[0,1,0],[0,0,1],[1,1,1]]
    // C[0,0] = 1*1+2*0+3*0 = 1
    // C[0,1] = 1*0+2*1+3*0 = 2
    // C[0,2] = 1*0+2*0+3*1 = 3
    // C[0,3] = 1*1+2*1+3*1 = 6
    // C[1,0] = 4*1+5*0+6*0 = 4
    // C[1,1] = 4*0+5*1+6*0 = 5
    // C[1,2] = 4*0+5*0+6*1 = 6
    // C[1,3] = 4*1+5*1+6*1 = 15

    float A[] = {1,2,3, 4,5,6};
    float B[] = {1,0,0, 0,1,0, 0,0,1, 1,1,1};
    int M=2, N=4, K=3;

    wubumm_vk_buf_t *gpu_a = wubumm_vk_buf_create(vk, M*K*sizeof(float), 0);
    wubumm_vk_buf_t *gpu_b = wubumm_vk_buf_create(vk, N*K*sizeof(float), 0);
    wubumm_vk_buf_t *gpu_c = wubumm_vk_buf_create(vk, M*N*sizeof(float), 0);

    wubumm_vk_buf_upload(vk, gpu_a, A, M*K*sizeof(float));
    wubumm_vk_buf_upload(vk, gpu_b, B, N*K*sizeof(float));

    uint32_t p[] = {(uint32_t)M, (uint32_t)N, (uint32_t)K, 0, 0, 0};
    wubumm_vk_buf_t *bufs[] = {gpu_a, gpu_b, gpu_c};
    wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, M, N, 1);

    float C[8];
    wubumm_vk_buf_download(vk, gpu_c, C, M*N*sizeof(float));

    printf("GEMM test: C[2,4] = A[2,3] * B[4,3]\n");
    printf("Expected: [[1,2,3,6],[4,5,6,15]]\n");
    printf("Got:      [[%.0f,%.0f,%.0f,%.0f],[%.0f,%.0f,%.0f,%.0f]]\n",
        C[0], C[1], C[2], C[3], C[4], C[5], C[6], C[7]);

    int pass = 1;
    float expected[] = {1,2,3,6,4,5,6,15};
    for (int i = 0; i < 8; i++) {
        if (fabsf(C[i] - expected[i]) > 0.01f) {
            printf("FAIL: C[%d] = %.4f, expected %.4f\n", i, C[i], expected[i]);
            pass = 0;
        }
    }
    if (pass) printf("PASS!\n");

    wubumm_vk_buf_destroy(vk, gpu_a);
    wubumm_vk_buf_destroy(vk, gpu_b);
    wubumm_vk_buf_destroy(vk, gpu_c);
    wubumm_vk2_destroy(vk);

    return pass ? 0 : 1;
}
