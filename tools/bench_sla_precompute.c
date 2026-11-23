/* Bench CPU precompute required by h3_sla_attention.slang:
 * H[h] = K[h]^T @ V[h] (HDIM x HDIM, inner N), Z[h] = sum_k K[h,k]. */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>

#define N 800
#define HEADS 56
#define HDIM 128

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(void) {
    size_t n = (size_t)N * HEADS * HDIM;
    float *K = (float *)malloc(n * sizeof(float));
    float *V = (float *)malloc(n * sizeof(float));
    float *H = (float *)calloc((size_t)HEADS * HDIM * HDIM, sizeof(float));
    float *Z = (float *)calloc((size_t)HEADS * HDIM, sizeof(float));
    if (!K || !V || !H || !Z) return 2;
    srand(42);
    for (size_t i = 0; i < n; i++) { K[i] = (rand() / (float)RAND_MAX) - 0.5f; V[i] = (rand() / (float)RAND_MAX) - 0.5f; }

    double t0 = now_s();
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < HEADS; h++) {
        float *Hh = H + (size_t)h * HDIM * HDIM;
        float *Zh = Z + (size_t)h * HDIM;
        for (int k = 0; k < N; k++) {
            const float *Kk = K + ((size_t)k * HEADS + h) * HDIM;
            const float *Vk = V + ((size_t)k * HEADS + h) * HDIM;
            for (int d = 0; d < HDIM; d++) Zh[d] += Kk[d];
            for (int i = 0; i < HDIM; i++) {
                float kval = Kk[i];
                const float *vrow = Vk;
                float *hrow = Hh + (size_t)i * HDIM;
                #pragma omp simd
                for (int j = 0; j < HDIM; j++) hrow[j] += kval * vrow[j];
            }
        }
    }
    double dt = now_s() - t0;
    printf("SLA_PRECOMPUTE_BENCH: %.3fs H[0]=%.6f Z[0]=%.6f\n", dt, H[0], Z[0]);
    free(K); free(V); free(H); free(Z);
    return 0;
}
