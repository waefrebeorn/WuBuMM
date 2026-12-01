/* tools/bench_gpu_gemm_bar.c — prove the BAR-placement fix in wubumm_gpu_gemm, and that it does not change results.
 *
 * wubumm_gpu_gemm used to allocate all three operands with host_visible=1 (BAR memory). Past the ~256 MB BAR window the
 * allocator's fallback chain silently lands in system RAM, so a large GEMM read and wrote its operands over PCIe. The
 * fix asks for device-local above 32 MB and lets upload/download stage. Set WUBUMM_GEMM_BAR_FORCE=1 to reproduce the
 * old behaviour on the same binary.
 *
 * usage: bench_gpu_gemm_bar
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "wubumm_gpu.h"

static double now_ms(void) {
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
}
static uint32_t rs = 0xC0FFEEu;
static float fr(void) {
    rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5;
    return (float)((double)(rs >> 8) / 16777216.0) * 2.0f - 1.0f;
}

static void one(wubumm_gpu_t *g, const char *label, int M, int N, int K, int check) {
    float *A = malloc(sizeof(float) * (size_t)M * K);
    float *B = malloc(sizeof(float) * (size_t)N * K);
    float *C = malloc(sizeof(float) * (size_t)M * N);
    if (!A || !B || !C) { printf("%-10s host alloc failed\n", label); return; }
    for (size_t i = 0; i < (size_t)M * K; i++) A[i] = fr() * 0.05f;
    for (size_t i = 0; i < (size_t)N * K; i++) B[i] = fr() * 0.05f;

    double t0 = now_ms();
    int rc = wubumm_gpu_gemm(g, A, B, C, M, N, K);
    double dt = now_ms() - t0;
    if (rc != 0) { printf("%-10s wubumm_gpu_gemm rc=%d\n", label, rc); free(A); free(B); free(C); return; }

    double flops = 2.0 * M * N * (double)K;
    printf("%-10s M=%-6d N=%-6d K=%-6d  %8.2f ms  %9.1f GFLOP/s", label, M, N, K, dt, flops / dt / 1e6);

    if (check) {
        double worst = 0.0;
        for (int m = 0; m < 8; m++) {
            for (int n = 0; n < 8; n++) {
                double ref = 0.0;
                for (int k = 0; k < K; k++) ref += (double)A[(size_t)m * K + k] * (double)B[(size_t)n * K + k];
                double d = fabs(ref - (double)C[(size_t)m * N + n]);
                double rel = d / (fabs(ref) + 1e-9);
                if (rel > worst) worst = rel;
            }
        }
        printf("   max rel err (8x8 corner) %.3e", worst);
    }
    printf("\n");
    free(A); free(B); free(C);
}

int main(void) {
    wubumm_gpu_t *g = wubumm_gpu_create();
    if (!g || !wubumm_gpu_get_vk(g)) { fprintf(stderr, "no vulkan context\n"); return 2; }
    printf("WUBUMM_GEMM_BAR_FORCE=%s\n", getenv("WUBUMM_GEMM_BAR_FORCE") ? "1 (old always-BAR behaviour)" : "unset (fix active)");

    one(g, "small", 512, 512, 512, 1);
    one(g, "bar-edge", 4096, 4096, 512, 1);     /* C = 64 MB: above the 32 MB threshold, still inside the BAR window */
    one(g, "big", 8192, 8192, 1024, 1);         /* C = 256 MB: at/over the BAR window */
    return 0;
}
