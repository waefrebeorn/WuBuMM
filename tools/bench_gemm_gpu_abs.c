/* bench_gemm_gpu_abs.c — does the device-resident INT8 -> f16 tensor-core GEMM agree with a
 * double-precision reference, and how fast is it at the DiT's real shapes?
 *
 * WuBuTiling's rule: a benchmark of an implementation is worthless until it agrees with an
 * independent one on the same inputs. So the reference is computed here in double from the same
 * INT8 bytes the device consumes, every output element is compared, and only then does the timer
 * start.
 *
 *   call vcvars64 && cl /O2 /std:c11 /Isrc /Isrc\vulkan /IC:\VulkanSDK\1.4.357.0\Include ^
 *        /Fe:build\bench_gemm_gpu_abs.exe tools\bench_gemm_gpu_abs.c src\wubumm_gemm_gpu.c ^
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

static uint32_t s_rng = 0x12345678u;
static uint32_t rng_u32(void) {
    s_rng ^= s_rng << 13; s_rng ^= s_rng >> 17; s_rng ^= s_rng << 5;
    return s_rng;
}
static float rng_f32(void) { return ((float)(rng_u32() >> 8) / 16777216.0f) * 2.0f - 1.0f; }

int main(int argc, char **argv) {
    const int M = (argc > 1) ? atoi(argv[1]) : 448;
    const int N = (argc > 2) ? atoi(argv[2]) : 5376;
    const int K = (argc > 3) ? atoi(argv[3]) : 5376;
    const int reps = (argc > 4) ? atoi(argv[4]) : 3;

    printf("shape M=%d N=%d K=%d reps=%d   (%.2f GFLOP per GEMM)\n",
           M, N, K, reps, 2.0 * M * N * K / 1e9);

    float  *A = (float *)malloc((size_t)M * K * sizeof(float));
    int8_t *W = (int8_t *)malloc((size_t)N * K);
    float  *sc = (float *)malloc((size_t)N * sizeof(float));
    float  *C = (float *)malloc((size_t)M * N * sizeof(float));
    if (!A || !W || !sc || !C) { fprintf(stderr, "host alloc failed\n"); return 1; }

    for (size_t i = 0; i < (size_t)M * K; i++) A[i] = rng_f32();
    for (size_t i = 0; i < (size_t)N * K; i++) W[i] = (int8_t)((int)(rng_u32() % 255) - 127);
    for (int n = 0; n < N; n++) sc[n] = 0.0005f + 0.0009f * (float)(n % 17) / 17.0f;

    /* Reference in double, straight from the INT8 bytes. */
    printf("reference (double, CPU) ..."); fflush(stdout);
    const double t_ref0 = now_s();
    for (int m = 0; m < M; m++) {
        const float *am = A + (size_t)m * K;
        float *cm = C + (size_t)m * N;
        for (int n = 0; n < N; n++) {
            const int8_t *wn = W + (size_t)n * K;
            double acc = 0.0;
            for (int k = 0; k < K; k++) acc += (double)am[k] * (double)wn[k];
            cm[n] = (float)(acc * (double)sc[n]);
        }
    }
    printf(" %.1f s\n", now_s() - t_ref0);

    /* Keep a copy so the gate is against the reference, not against whatever the GPU wrote. */
    float *ref = (float *)malloc((size_t)M * N * sizeof(float));
    memcpy(ref, C, (size_t)M * N * sizeof(float));
    memset(C, 0, (size_t)M * N * sizeof(float));

    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "no Vulkan context\n"); return 1; }

    const double t_up0 = now_s();
    wubumm_gemm_w_t *w = wubumm_gemm_w_create(vk, W, sc, (uint32_t)N, (uint32_t)K);
    const double t_up = now_s() - t_up0;
    if (!w) { fprintf(stderr, "weight upload failed\n"); return 1; }
    printf("weight resident (INT8 -> f16 mirror on device): %.1f ms for %.1f MB int8\n",
           t_up * 1e3, (double)N * K / 1e6);

    if (wubumm_gemm_gpu_run(w, A, C, (uint32_t)M) != 0) {
        fprintf(stderr, "GEMM run failed\n");
        return 1;
    }

    /* ---- gate ---- */
    double max_abs = 0.0, ss = 0.0, sa = 0.0, sb = 0.0, sab = 0.0;
    for (size_t i = 0; i < (size_t)M * N; i++) {
        const double d = (double)C[i] - (double)ref[i];
        if (fabs(d) > max_abs) max_abs = fabs(d);
        ss += d * d;
        const double a = (double)C[i], b = (double)ref[i];
        sa += a * a; sb += b * b; sab += a * b;
    }
    const double rms = sqrt(ss / ((double)M * N));
    const double cos = sab / sqrt(sa * sb + 1e-30);
    double ref_rms = sqrt(sb / ((double)M * N));
    printf("\nGATE  max|d| %.3e   rms %.3e   ref rms %.3f   cos %.9f\n", max_abs, rms, ref_rms, cos);
    const int pass = (cos >= 0.9999) && (rms <= 1e-3 * ref_rms);
    printf("GATE  %s (cos >= 0.9999 and rms <= 1e-3 * ref rms)\n", pass ? "PASS" : "FAIL");

    /* ---- time ---- */
    double best = 1e9;
    for (int r = 0; r < reps; r++) {
        const double t0 = now_s();
        wubumm_gemm_gpu_run(w, A, C, (uint32_t)M);
        const double dt = now_s() - t0;
        const double gflops = 2.0 * M * N * K / (dt * 1e9);
        printf("  run %d: %.3f ms  %.1f GFLOP/s  (kernel only %.3f ms, %.1f GFLOP/s)\n",
               r + 1, dt * 1e3, gflops,
               wubumm_gemm_gpu_last_ms(w), wubumm_gemm_gpu_last_gflops(w));
        if (dt < best) best = dt;
    }
    printf("\nbest end-to-end: %.3f ms  %.1f GFLOP/s\n", best * 1e3, 2.0 * M * N * K / (best * 1e9));

    wubumm_gemm_w_free(w);
    free(A); free(W); free(sc); free(C); free(ref);
    return pass ? 0 : 2;
}
