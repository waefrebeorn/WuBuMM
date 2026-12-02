/* A/B the two int8 x f32 GEMM kernels on identical data: gate first, then time.
 *
 * WuBuTiling's rule, borrowed: a benchmark of two implementations is worthless until the two agree on
 * the same inputs, so this compares every output element before it reports a single time.
 *
 *   cc -std=c11 -O2 -mavx2 -mfma -fopenmp -o build/bench_gemm_mr8.exe tools/bench_gemm_mr8.c \
 *      src/gemv_int8_fast.c src/gemm_int8_mr8.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

void gemm_int8_f32_rowdot(const int8_t *B, const float *scale_b, const float *A, float *C,
                          int M, int K, int N);
int gemm_int8_f32_mr8(const int8_t *B, const float *scale_b, const float *A, float *C,
                      int M, int K, int N);
int gemm_q8_f32(const int8_t *B, const float *scale_b, const float *A, float *C, int M, int K, int N);

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    int M = 5376, K = 5376, N = 1024;
    if (argc > 3) { M = atoi(argv[1]); K = atoi(argv[2]); N = atoi(argv[3]); }

    int8_t *B = malloc((size_t)M * K);
    float *sc = malloc((size_t)M * sizeof(float));
    float *A = malloc((size_t)N * K * sizeof(float));
    float *C1 = malloc((size_t)N * M * sizeof(float));
    float *C2 = malloc((size_t)N * M * sizeof(float));
    float *C3 = malloc((size_t)N * M * sizeof(float));
    if (!B || !sc || !A || !C1 || !C2) { printf("oom\n"); return 1; }

    for (int r = 0; r < M; r++) {
        sc[r] = 0.001f + 0.004f * (float)(r % 97) / 97.0f;
        int8_t *row = B + (size_t)r * K;
        for (int c = 0; c < K; c++) row[c] = (int8_t)((r * 31 + c * 17) % 127 - 63);
    }
    for (size_t i = 0; i < (size_t)N * K; i++)
        A[i] = (float)((int)(i * 1103515245u % 20000) - 10000) / 10000.0f;

    double t0 = now_s();
    gemm_int8_f32_rowdot(B, sc, A, C1, M, K, N);
    double t1 = now_s() - t0;

    t0 = now_s();
    gemm_int8_f32_mr8(B, sc, A, C2, M, K, N);
    double t2 = now_s() - t0;

    t0 = now_s();
    gemm_q8_f32(B, sc, A, C3, M, K, N);
    double t3 = now_s() - t0;

    /* gate: the two kernels accumulate in different orders, so compare relative, not bitwise */
    double num = 0, d1 = 0, d2 = 0, mx = 0;
    for (size_t i = 0; i < (size_t)N * M; i++) {
        double a = C1[i], b = C2[i];
        num += a * b; d1 += a * a; d2 += b * b;
        double ad = fabs(a - b);
        if (ad > mx) mx = ad;
    }
    const double cosv = num / sqrt(d1 * d2 + 1e-30);
    double num3 = 0, e3 = 0;
    for (size_t i = 0; i < (size_t)N * M; i++) { num3 += (double)C1[i] * C3[i]; e3 += (double)C3[i] * C3[i]; }
    const double cosq = num3 / sqrt(d1 * e3 + 1e-30);
    const double gflop = 2.0 * (double)M * (double)K * (double)N / 1e9;

    printf("M=%d K=%d N=%d\n", M, K, N);
    printf("  gate: cos %.9f  max|diff| %.6g\n", cosv, mx);
    printf("  row-dot %7.3f s  %7.2f GFLOP/s\n", t1, gflop / t1);
    printf("  mr8     %7.3f s  %7.2f GFLOP/s   speedup %.2fx\n", t2, gflop / t2, t1 / t2);
    printf("  q8      %7.3f s  %7.2f GFLOP/s   speedup %.2fx   gate cos %.7f\n", t3, gflop / t3, t1 / t3, cosq);
    return (cosv > 0.9999999 && cosq > 0.9999) ? 0 : 3;
}
