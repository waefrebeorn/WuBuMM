/* test_gemm_bf16.c — Differential: GPU GEMM BF16 vs CPU wubumm_gemm_bf16
 * (the exact primitive the flow model uses). Verifies the shader reads packed
 * uint16 weights 1:1 with no transpose. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"
#include "wubumm_matmul.h"

static void cpu_gemm_bf16(const float *A, const uint16_t *B, float *C, int M, int N, int K) {
    wubumm_gemm_bf16(A, B, C, M, N, K); /* C[M,K] = A[M,N] * B[N,K] */
}

int main(int argc, char **argv) {
    int M = (argc > 1) ? atoi(argv[1]) : 64;
    int N = (argc > 2) ? atoi(argv[2]) : 128;
    int K = (argc > 3) ? atoi(argv[3]) : 96;
    printf("=== GEMM BF16 differential M=%d N=%d K=%d ===\n", M, N, K);

    wubumm_gpu_t *g = wubumm_gpu_create();
    if (!wubumm_gpu_available(g)) { printf("NO GPU\n"); return 2; }

    float *A = malloc((size_t)M * N * sizeof(float));
    uint16_t *B = malloc((size_t)N * K * sizeof(uint16_t));
    float *Cgpu = calloc((size_t)M * N, sizeof(float));
    float *Ccpu = calloc((size_t)M * N, sizeof(float));
    srand(7);
    for (int i = 0; i < M * N; i++) A[i] = ((rand() % 2000) - 1000) / 500.0f;
    for (int i = 0; i < N * K; i++) {
        float f = ((rand() % 2000) - 1000) / 500.0f;
        uint32_t u; memcpy(&u, &f, 4); B[i] = (uint16_t)(u >> 16);
    }

    cpu_gemm_bf16(A, B, Ccpu, M, K, N);
    wubumm_gpu_gemm_bf16(g, A, B, Cgpu, M, K, N);

    float maxd = 0, rms = 0; int finite = 1;
    for (int i = 0; i < M * N; i++) {
        if (!isfinite(Cgpu[i])) finite = 0;
        float d = fabsf(Cgpu[i] - Ccpu[i]);
        if (d > maxd) maxd = d;
        rms += (double)d * d;
    }
    rms = sqrt(rms / (M * N));
    int pass = finite && maxd < 0.05f;
    printf("  finite=%d maxdiff=%.6f rms=%.6f -> %s\n", finite, maxd, rms, pass ? "PASS" : "FAIL");
    printf("  gpu[0..4]=%.4f %.4f %.4f %.4f %.4f\n", Cgpu[0], Cgpu[1], Cgpu[2], Cgpu[3], Cgpu[4]);
    printf("  cpu[0..4]=%.4f %.4f %.4f %.4f %.4f\n", Ccpu[0], Ccpu[1], Ccpu[2], Ccpu[3], Ccpu[4]);

    free(A); free(B); free(Cgpu); free(Ccpu);
    wubumm_gpu_destroy(g);
    return pass ? 0 : 1;
}
