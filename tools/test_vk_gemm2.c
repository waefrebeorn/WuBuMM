/* test_vk_gemm2.c — larger GEMM benchmark */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubumm_vk.h"

static double now_s(void){
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

int main(void){
    printf("=== Vulkan GEMM scaling benchmark ===\n");
    wubumm_vk_ctx_t *ctx = wubumm_vk_create();
    if (!ctx){ printf("FAIL\n"); return 1; }
    printf("Device: %s\n", wubumm_vk_device_name(ctx));

    int sizes[] = {128, 256, 512, 1024, 2048};
    for (int s = 0; s < 5; s++){
        int M = sizes[s], N = sizes[s], K = sizes[s];
        size_t sz_a = (size_t)M*N*sizeof(float), sz_b = (size_t)N*K*sizeof(float), sz_c = (size_t)M*K*sizeof(float);
        float *A = malloc(sz_a), *B = malloc(sz_b);
        for (int i = 0; i < M*N; i++) A[i] = (float)(rand()%200-100)/100.0f;
        for (int i = 0; i < N*K; i++) B[i] = (float)(rand()%200-100)/100.0f;

        /* CPU */
        float *C_cpu = calloc(M*K, sizeof(float));
        double t0 = now_s();
        for (int m = 0; m < M; m++) for (int k = 0; k < K; k++){
            float sum = 0; for (int n = 0; n < N; n++) sum += A[m*N+n]*B[n*K+k];
            C_cpu[m*K+k] = sum;
        }
        double t_cpu = now_s() - t0;

        /* GPU */
        wubumm_vk_buf_t *a_buf = wubumm_vk_buf_create(ctx, sz_a, 0);
        wubumm_vk_buf_t *b_buf = wubumm_vk_buf_create(ctx, sz_b, 0);
        wubumm_vk_buf_t *c_buf = wubumm_vk_buf_create(ctx, sz_c, 0);
        wubumm_vk_buf_upload(ctx, a_buf, A, sz_a);
        wubumm_vk_buf_upload(ctx, b_buf, B, sz_b);
        wubumm_vk_gemm(ctx, a_buf, b_buf, c_buf, M, N, K);  /* warmup */
        wubumm_vk_wait(ctx);
        t0 = now_s();
        int iters = (M <= 256) ? 100 : 10;
        for (int i = 0; i < iters; i++) wubumm_vk_gemm(ctx, a_buf, b_buf, c_buf, M, N, K);
        wubumm_vk_wait(ctx);
        double t_gpu = (now_s() - t0) / iters;

        float *C_gpu = malloc(sz_c);
        wubumm_vk_buf_download(ctx, c_buf, C_gpu, sz_c);
        double maxd = 0; for (int i = 0; i < M*K; i++){ double d = fabs(C_gpu[i]-C_cpu[i]); if(d>maxd)maxd=d; }

        double gflops = (2.0*M*N*K) / (t_gpu * 1e9);
        printf("%4dx%4dx%4d: CPU=%7.2fms GPU=%7.3fms speedup=%5.1fx maxdiff=%.6f GFLOPS=%.1f\n",
               M,N,K, t_cpu*1000, t_gpu*1000, t_cpu/t_gpu, maxd, gflops);

        free(A);free(B);free(C_cpu);free(C_gpu);
        wubumm_vk_buf_destroy(ctx,a_buf);wubumm_vk_buf_destroy(ctx,b_buf);wubumm_vk_buf_destroy(ctx,c_buf);
    }
    wubumm_vk_destroy(ctx);
    return 0;
}
