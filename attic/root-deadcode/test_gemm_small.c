
#include <stdio.h>
#include <stdlib.h>
#include "wubumm_vk2.h"

int main() {
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) return 1;
    
    int M=8, N=16, K=16;
    float A[128], B[256], C[128];
    // Fill A
    for (int i = 0; i < 128; i++) A[i] = (float)(i+1);
    // Fill B
    for (int i = 0; i < 256; i++) B[i] = (float)(i+1);
    
    size_t a_sz = 128*4, b_sz = 256*4, c_sz = 128*4;
    wubumm_vk_buf_t *buf_a = wubumm_vk_buf_create(vk, a_sz, 0);
    wubumm_vk_buf_t *buf_b = wubumm_vk_buf_create(vk, b_sz, 0);
    wubumm_vk_buf_t *buf_c = wubumm_vk_buf_create(vk, c_sz, 0);
    wubumm_vk_buf_upload(vk, buf_a, A, a_sz);
    wubumm_vk_buf_upload(vk, buf_b, B, b_sz);
    
    uint32_t p[] = {M, N, K, 0, 0, 0};
    wubumm_vk_buf_t *bufs[] = {buf_a, buf_b, buf_c};
    int ret = wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, M, N, 1);
    printf("dispatch ret=%d\n", ret);
    
    wubumm_vk_buf_download(vk, buf_c, C, c_sz);
    printf("C by row:\n");
    for (int i = 0; i < M; i++) {
        float sum = 0;
        for (int j = 0; j < N; j++) sum += C[i*N+j];
        printf("  Row %d: sum=%.1f vals=", i, sum);
        for (int j = 0; j < N; j++) printf("%.0f ", C[i*N+j]);
        printf("\n");
    }
    
    wubumm_vk2_destroy(vk);
    return 0;
}
