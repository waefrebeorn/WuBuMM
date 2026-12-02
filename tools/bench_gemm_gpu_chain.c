/* bench_gemm_gpu_chain.c — what a transformer block actually costs when nothing waits on the CPU.
 *
 * bench_gemm_gpu_abs measures one GEMM including its host staging. A block is not one GEMM: it is
 * seven, chained, with the activation already on the device from the previous one. This bench keeps
 * both the activation and the result on the device between GEMMs (run_dev + f32_to_f16), so the only
 * host traffic is the first activation in and the last result out -- which is the shape the engine's
 * block loop will have once it uses this module.
 *
 *   call vcvars64 && cl /O2 /std:c11 /Isrc /Isrc\vulkan /IC:\VulkanSDK\1.4.357.0\Include ^
 *        /Fe:build\bench_gemm_gpu_chain.exe tools\bench_gemm_gpu_chain.c src\wubumm_gemm_gpu.c ^
 *        src\wubumm_vk2.c /link C:\VulkanSDK\1.4.357.0\Lib\vulkan-1.lib
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

#include "wubumm_gemm_gpu.h"

static double now_s(void) {
    struct timespec ts;
#ifdef _MSC_VER
    timespec_get(&ts, TIME_UTC);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t s_rng = 0x9e3779b9u;
static uint32_t rng_u32(void) { s_rng ^= s_rng << 13; s_rng ^= s_rng >> 17; s_rng ^= s_rng << 5; return s_rng; }
static float rng_f32(void) { return ((float)(rng_u32() >> 8) / 16777216.0f) * 2.0f - 1.0f; }

int main(int argc, char **argv) {
    const int M = (argc > 1) ? atoi(argv[1]) : 448;
    const int N = (argc > 2) ? atoi(argv[2]) : 5376;
    const int K = (argc > 3) ? atoi(argv[3]) : 5376;
    int n_gemm = (argc > 4) ? atoi(argv[4]) : 7;   /* a block: qkv, o, w1, w2, w3, ... */
    int blocks = (argc > 5) ? atoi(argv[5]) : 3;
    if (N != K) { fprintf(stderr, "chain needs N == K so the activation stays the same shape\n"); return 1; }

    const uint32_t mpad = wubumm_gemm_gpu_padded_m((uint32_t)M);
    printf("chain: M=%d N=K=%d  %d GEMMs/block x %d blocks  (%.2f GFLOP/block)\n",
           M, N, n_gemm, blocks, (double)n_gemm * 2.0 * mpad * N * K / 1e9);

    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "no Vulkan context\n"); return 1; }

    /* Weights: n_gemm distinct matrices, resident. */
    float *sc = (float *)malloc((size_t)N * sizeof(float));
    int8_t *W = (int8_t *)malloc((size_t)N * K);
    for (int n = 0; n < N; n++) sc[n] = 0.0005f + 0.0007f * (float)(n % 13) / 13.0f;
    for (size_t i = 0; i < (size_t)N * K; i++) W[i] = (int8_t)((int)(rng_u32() % 255) - 127);

    wubumm_gemm_w_t **wh = (wubumm_gemm_w_t **)calloc((size_t)n_gemm, sizeof(*wh));
    const double t_w0 = now_s();
    for (int g = 0; g < n_gemm; g++) {
        /* Same bytes for every matrix: this bench measures time, not content. */
        W[0] = (int8_t)(W[0] + 1);
        wh[g] = wubumm_gemm_w_create(vk, W, sc, (uint32_t)N, (uint32_t)K);
        if (!wh[g]) { fprintf(stderr, "weight %d failed\n", g); return 1; }
    }
    printf("weights resident: %.0f ms for %d x %.1f MB INT8\n",
           (now_s() - t_w0) * 1e3, n_gemm, (double)N * K / 1e6);

    /* Device-resident activation and result. */
    wubumm_vk_buf_t *a_f16 = wubumm_vk_buf_create(vk, (size_t)mpad * K * sizeof(uint16_t), 0);
    wubumm_vk_buf_t *c_f32 = wubumm_vk_buf_create(vk, (size_t)mpad * N * sizeof(float), 0);
    wubumm_vk_buf_t *a_f32 = wubumm_vk_buf_create(vk, (size_t)mpad * K * sizeof(float), 1);
    if (!a_f16 || !c_f32 || !a_f32) { fprintf(stderr, "activation buffers failed\n"); return 1; }

    float *host_a = (float *)calloc((size_t)mpad * K, sizeof(float));
    for (size_t i = 0; i < (size_t)M * K; i++) host_a[i] = rng_f32() * 0.1f;
    wubumm_vk_buf_upload(vk, a_f32, host_a, (size_t)mpad * K * sizeof(float));
    wubumm_vk_wait(vk);
    wubumm_vk_f32_to_f16(vk, a_f16, a_f32, mpad * K);
    wubumm_vk_wait(vk);

    double best = 1e9;
    for (int b = 0; b < blocks; b++) {
        wubumm_vk_wait(vk);
        const double t0 = now_s();
        for (int g = 0; g < n_gemm; g++) {
            if (wubumm_gemm_gpu_run_dev(wh[g], a_f16, c_f32, (uint32_t)M) != 0) {
                fprintf(stderr, "gemm %d failed\n", g);
                return 1;
            }
            /* Next GEMM consumes this result: widen in place on the device, no host round trip. */
            if (g + 1 < n_gemm) wubumm_vk_f32_to_f16(vk, a_f16, c_f32, mpad * N);
        }
        wubumm_vk_wait(vk);
        const double dt = now_s() - t0;
        const double gflop = (double)n_gemm * 2.0 * mpad * N * K;
        printf("  block %d: %.2f ms total  %.2f ms/GEMM  %.1f GFLOP/s\n",
               b + 1, dt * 1e3, dt * 1e3 / n_gemm, gflop / (dt * 1e9));
        if (dt < best) best = dt;
    }
    printf("\nbest block: %.2f ms  (%.2f ms/GEMM, %.1f GFLOP/s)\n",
           best * 1e3, best * 1e3 / n_gemm,
           (double)n_gemm * 2.0 * mpad * N * K / (best * 1e9));
    printf("projection at 50 blocks: %.2f s per forward\n", best * 50.0);

    for (int g = 0; g < n_gemm; g++) wubumm_gemm_w_free(wh[g]);
    free(wh); free(sc); free(W); free(host_a);
    return 0;
}
