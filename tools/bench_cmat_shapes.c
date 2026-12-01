/* tools/bench_cmat_shapes.c — throughput of the live f16 cooperative-matrix GEMM at the shapes the denoiser uses.
 *
 * The decision data in knowledge/wubumm/FUSED_INT8_VS_F16_DECISION_2026-12-01.md came from one VAE matrix. To know what
 * a denoise step actually costs, the kernel has to be timed at the transformer's own shapes (N=28672, K=5376 for fc1;
 * N=5376, K=14336 for fc2's transpose, etc.) and at the token counts those run with.
 *
 * No numerical reference here on purpose: a double reference at 28672x5376xM is minutes per case, and accuracy is
 * already gated elsewhere (bench_i8_vs_f16, the block parity tools). This measures GFLOP/s and the implied weight-read
 * bandwidth, i.e. whether a shape is compute- or memory-limited.
 *
 * usage: bench_cmat_shapes [M,N,K ...]   (defaults are the H3 feed-forward shapes)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "h3vk2_f16.h"
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"

static double now_ms(void) {
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
}
static uint32_t rs = 0x1234567u;
static float fr(void) {
    rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5;
    return (float)((double)(rs >> 8) / 16777216.0) * 2.0f - 1.0f;
}

int main(int argc, char **argv) {
    /* H3: HIDDEN 5376, INNER 7168, FFN 14336. fc1 is [FFN,HIDDEN], fc2 is [HIDDEN,FFN]. Token counts to try. */
    uint32_t cases[] = {
        2048, 14336, 5376,   /* down: A[2048,5376] * W[14336,5376]^T */
        2048, 5376, 14336,   /* up  : A[2048,14336] * W[5376,14336]^T */
        8192, 5376, 14336,
        8192, 14336, 5376,
    };
    uint32_t nc = sizeof cases / sizeof cases[0] / 3u;   /* cases are (M,N,K) triples, not scalars */
    uint32_t *list = cases;
    if (argc >= 4) {
        nc = (uint32_t)(argc - 1) / 3u;
        list = malloc(sizeof(uint32_t) * nc * 3);
        for (uint32_t i = 0; i < nc * 3u; i++) list[i] = (uint32_t)atoi(argv[i + 1]);
    }

    wubumm_gpu_t *gpu = wubumm_gpu_create();
    wubumm_vk_ctx_t *vk = wubumm_gpu_get_vk(gpu);
    if (!vk) { fprintf(stderr, "no vulkan context\n"); return 2; }

    printf("%8s %8s %8s  %9s %11s %11s %9s\n", "M", "N", "K", "ms", "GFLOP/s", "GB/s(w)", "%peak");
    const double peak = 43000.0;   /* 2080 SUPER fp16 tensor, GFLOP/s, for a ratio only */
    for (uint32_t c = 0; c < nc; c++) {
        uint32_t M = list[c * 3], N = list[c * 3 + 1], K = list[c * 3 + 2];
        uint16_t *A = malloc(sizeof(uint16_t) * (size_t)M * K);
        uint16_t *W = malloc(sizeof(uint16_t) * (size_t)N * K);
        if (!A || !W) { fprintf(stderr, "host alloc failed for %ux%ux%u\n", M, N, K); return 2; }
        for (size_t i = 0; i < (size_t)M * K; i++) A[i] = f2h(fr() * 0.05f);
        for (size_t i = 0; i < (size_t)N * K; i++) W[i] = f2h(fr() * 0.05f);

        wubumm_vk_buf_t *bA = wubumm_vk_buf_create(vk, sizeof(uint16_t) * (size_t)M * K, 1);
        wubumm_vk_buf_t *bW = wubumm_vk_buf_create(vk, sizeof(uint16_t) * (size_t)N * K, 1);
        wubumm_vk_buf_t *bC = wubumm_vk_buf_create(vk, sizeof(float) * (size_t)M * N, 1);
        if (!bA || !bW || !bC) {
            /* A 8192x14336x5376 case is ~1.2 GB of weights: report the ceiling instead of dying. */
            printf("%8u %8u %8u  allocation failed (VRAM)\n", M, N, K);
            free(A); free(W);
            continue;
        }
        wubumm_vk_buf_upload(vk, bA, A, sizeof(uint16_t) * (size_t)M * K);
        wubumm_vk_buf_upload(vk, bW, W, sizeof(uint16_t) * (size_t)N * K);
        wubumm_vk_wait_uploads(vk);

        int rc = wubumm_vk_gemm_coopmat_v6(vk, bC, bA, bW, M, N, K);
        if (rc != 0) { printf("%8u %8u %8u  coopmat_v6 rc=%d\n", M, N, K, rc); continue; }

        /* Which variant actually wins, per shape? force 0 = auto, 1 = no v9/v10, 2 = v9, 3 = v10.
         * A shape that qualifies for v10 but silently runs v6 shows up here as a large ratio. */
        int reps = 3;
        double best = 1e30, best_by_force[4] = {1e30, 1e30, 1e30, 1e30};
        for (int f = 0; f < 4; f++) {
            wubumm_vk_gemm_force(f);
            for (int r = 0; r < reps; r++) {
                double t0 = now_ms();
                int rc2 = wubumm_vk_gemm_coopmat_v6(vk, bC, bA, bW, M, N, K);
                double dt = now_ms() - t0;
                if (rc2 != 0) { best_by_force[f] = -1.0; break; }
                if (dt < best_by_force[f]) best_by_force[f] = dt;
            }
            if (best_by_force[f] > 0.0 && best_by_force[f] < best) best = best_by_force[f];
        }
        wubumm_vk_gemm_force(0);
        double flops = 2.0 * M * N * (double)K;
        double wbytes = (double)N * K * 2.0;
        printf("%8u %8u %8u  %9.3f %11.1f %11.1f %8.1f%%   auto %6.1f  no9/10 %6.1f  v9 %6.1f  v10 %6.1f\n", M, N, K,
               best, flops / best / 1e6,
               wbytes / best / 1e6, 100.0 * (flops / best / 1e6) / peak, best_by_force[0], best_by_force[1],
               best_by_force[2], best_by_force[3]);
        wubumm_vk_buf_destroy(vk, bA);
        wubumm_vk_buf_destroy(vk, bW);
        wubumm_vk_buf_destroy(vk, bC);
        free(A); free(W);
    }
    return 0;
}
