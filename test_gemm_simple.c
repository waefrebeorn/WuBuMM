
#include <stdio.h>
#include <stdlib.h>
#include "wubumm_vk2.h"

int main() {
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) return 1;
    
    int M = 4, N = 4, K = 4;
    float A[16], B[16], C[16] = {0};
    for (int i = 0; i < 16; i++) { A[i] = (float)(i+1); B[i] = (float)(i+1); }
    
    size_t sz = M*K*4;
    wubumm_vk_buf_t *buf_a = wubumm_vk_buf_create(vk, sz, 0);
    wubumm_vk_buf_t *buf_b = wubumm_vk_buf_create(vk, sz, 0);
    wubumm_vk_buf_t *buf_c = wubumm_vk_buf_create(vk, M*N*4, 0);
    wubumm_vk_buf_upload(vk, buf_a, A, sz);
    wubumm_vk_buf_upload(vk, buf_b, B, sz);
    
    uint32_t p[] = {M, N, K, 0, 0, 0};
    wubumm_vk_buf_t *bufs[] = {buf_a, buf_b, buf_c};
    int ret = wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, M, N, 1);
    printf("dispatch ret=%d\n", ret);
    
    wubumm_vk_buf_download(vk, buf_c, C, M*N*4);
    printf("C:\n");
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) printf("%10.1f ", C[i*N+j]);
        printf("\n");
    }
    
    // CPU reference
    printf("Expected:\n");
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0;
            for (int k = 0; k < K; k++) sum += A[i*K+k] * B[j*K+k];
            printf("%10.1f ", sum);
        }
        printf("\n");
    }
    
    wubumm_vk2_destroy(vk);
    return 0;
}
