#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include "wubumm_matmul.h"

int main() {
    long M = 8192, K = 2048;
    uint16_t *W = calloc(M*K, sizeof(uint16_t));
    float *x = calloc(K, sizeof(float));
    float *y = calloc(M, sizeof(float));

    for (long i = 0; i < K; i++) x[i] = (float)(i % 100) / 100.0f - 0.5f;
    for (long i = 0; i < M*K; i++) {
        float v = (float)(i % 100) / 100.0f - 0.5f;
        wubumm_f32_to_bf16(&v, &W[i], 1);
    }

    printf("OMP max threads: %d\n", omp_get_max_threads());

    /* Warm up */
    wubumm_gemv_bf16_mt(W, x, y, M, K);

    double t0 = omp_get_wtime();
    for (int i = 0; i < 51; i++) {
        wubumm_gemv_bf16_mt(W, x, y, M, K);
    }
    double t1 = omp_get_wtime();
    printf("51 GEMVs: %.3f s (%.3f ms/GEMV)\n", t1-t0, (t1-t0)/51*1000);

    free(W); free(x); free(y);
    return 0;
}
