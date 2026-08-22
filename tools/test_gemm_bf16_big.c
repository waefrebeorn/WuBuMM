#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <string.h>
#include <time.h>
#include "wubumm_matmul.h"

int main() {
    long M = 17, K = 2048, N = 8192;
    float *A = calloc(M*K, sizeof(float));
    uint16_t *B = calloc(N*K, sizeof(uint16_t));
    float *C = calloc(M*N, sizeof(float));

    for (long i = 0; i < M*K; i++) A[i] = (float)(i % 100) / 100.0f - 0.5f;
    for (long i = 0; i < N*K; i++) {
        float v = (float)(i % 100) / 100.0f - 0.5f;
        wubumm_f32_to_bf16(&v, &B[i], 1);
    }

    printf("OMP max threads: %d\n", omp_get_max_threads());
    printf("GEMM: [%ld, %ld] x [%ld, %ld] -> [%ld, %ld]\n", M, K, N, K, M, N);

    /* Warm up */
    wubumm_gemm_bf16(A, B, C, M, K, N);

    double t0 = omp_get_wtime();
    for (int i = 0; i < 10; i++) {
        wubumm_gemm_bf16(A, B, C, M, K, N);
    }
    double t1 = omp_get_wtime();
    printf("10 GEMMs: %.3f s (%.1f ms/GEMM)\n", t1-t0, (t1-t0)/10*1000);
    printf("C[0] = %.6f\n", C[0]);

    free(A); free(B); free(C);
    return 0;
}
