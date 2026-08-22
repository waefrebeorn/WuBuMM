/* test_vk_gemm.c — benchmark Vulkan GPU GEMM vs CPU GEMM */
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
    printf("=== Vulkan GEMM benchmark ===\n");
    wubumm_vk_ctx_t *ctx = wubumm_vk_create();
    if (!ctx){ printf("FAIL: no Vulkan context\n"); return 1; }
    printf("Device: %s\n", wubumm_vk_device_name(ctx));

    /* Test: C[M,K] = A[M,N] * B[N,K] */
    const int M = 256, N = 256, K = 256;
    size_t sz_a = (size_t)M * N * sizeof(float);
    size_t sz_b = (size_t)N * K * sizeof(float);
    size_t sz_c = (size_t)M * K * sizeof(float);

    /* Initialize inputs */
    float *A = malloc(sz_a), *B = malloc(sz_b);
    srand(42);
    for (int i = 0; i < M*N; i++) A[i] = (float)(rand()%200-100)/100.0f;
    for (int i = 0; i < N*K; i++) B[i] = (float)(rand()%200-100)/100.0f;

    /* --- CPU reference --- */
    float *C_cpu = calloc(M*K, sizeof(float));
    double t0 = now_s();
    /* GPU shader computes C = A * B^T (B stored row-major [N,K]); match it. */
    for (int m = 0; m < M; m++) for (int k = 0; k < K; k++){
        float sum = 0;
        for (int n = 0; n < N; n++) sum += A[m*N+n] * B[k*K+n];
        C_cpu[m*K+k] = sum;
    }
    double t_cpu = now_s() - t0;
    printf("CPU GEMM (%dx%dx%d): %.3f ms\n", M, N, K, t_cpu*1000);

    /* --- GPU via Vulkan --- */
    wubumm_vk_buf_t *a_buf = wubumm_vk_buf_create(ctx, sz_a, 0);
    wubumm_vk_buf_t *b_buf = wubumm_vk_buf_create(ctx, sz_b, 0);
    wubumm_vk_buf_t *c_buf = wubumm_vk_buf_create(ctx, sz_c, 0);
    if (!a_buf || !b_buf || !c_buf){ printf("FAIL: buffer alloc\n"); return 1; }

    wubumm_vk_buf_upload(ctx, a_buf, A, sz_a);
    wubumm_vk_buf_upload(ctx, b_buf, B, sz_b);

    /* Warmup */
    wubumm_vk_gemm(ctx, a_buf, b_buf, c_buf, M, N, K);
    wubumm_vk_wait(ctx);

    /* Timed run */
    t0 = now_s();
    int iters = 100;
    for (int i = 0; i < iters; i++){
        wubumm_vk_gemm(ctx, a_buf, b_buf, c_buf, M, N, K);
    }
    wubumm_vk_wait(ctx);
    double t_gpu = (now_s() - t0) / iters;
    printf("GPU GEMM (%dx%dx%d): %.3f ms (avg of %d)\n", M, N, K, t_gpu*1000, iters);

    /* Read back and verify */
    float *C_gpu = malloc(sz_c);
    wubumm_vk_buf_download(ctx, c_buf, C_gpu, sz_c);

    double maxdiff = 0, rmsdiff = 0;
    for (int i = 0; i < M*K; i++){
        double d = fabs(C_gpu[i] - C_cpu[i]);
        if (d > maxdiff) maxdiff = d;
        rmsdiff += d*d;
    }
    rmsdiff = sqrt(rmsdiff / (M*K));
    printf("Max diff: %.6f, RMS diff: %.6f\n", maxdiff, rmsdiff);
    printf("Speedup: %.1fx\n", t_cpu / t_gpu);

    int pass = (maxdiff < 0.1f);  /* FP32 tile accumulate may differ slightly */
    printf("%s\n", pass ? "ALL PASSED" : "FAILED (diff too large)");

    free(A); free(B); free(C_cpu); free(C_gpu);
    wubumm_vk_buf_destroy(ctx, a_buf);
    wubumm_vk_buf_destroy(ctx, b_buf);
    wubumm_vk_buf_destroy(ctx, c_buf);
    wubumm_vk_destroy(ctx);
    return pass ? 0 : 1;
}
