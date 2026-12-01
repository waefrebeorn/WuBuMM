/* tools/bench_i8_vs_f16.c — decide with numbers: fused INT8 (folded activations) vs the live f16 coopmat GEMM.
 *
 * The production path (h3vk2_safetensors_v2.c) dequantises INT8 weights, rotates them, widens to f16 and calls
 * wubumm_vk_gemm_coopmat_v6. The candidate path rotates the activations once and calls gemm_i8_rb, which reads the
 * packed INT8 weights directly and never materialises a wide copy.
 *
 * This runs both on the same matrix, on the GPU, and reports accuracy against a double reference plus latency and the
 * weight bytes each path has to hold. It mutates nothing in the engine.
 *
 * usage: bench_i8_vs_f16 <weights.safetensors> <weight_tensor> <scale_tensor> [N] [M]
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "wubumm_convrot.h"
#include "wubumm_gpu.h"
#include "wubumm_safetensors.h"
#include "wubumm_vk2.h"
#include "h3vk2_f16.h"

static unsigned long long rs = 0x9E3779B97F4A7C15ull;
static float fr(void) {
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return (float)((double)(rs >> 11) / 9007199254740992.0) * 2.0f - 1.0f;
}
static double now_ms(void) {
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <weights.safetensors> <weight_tensor> <scale_tensor> [N] [M]\n", argv[0]);
        return 2;
    }
    int N = argc > 4 ? atoi(argv[4]) : 2048;
    int M = argc > 5 ? atoi(argv[5]) : 128;

    wubumm_st_t *st = wubumm_st_open(argv[1]);
    if (!st) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
    const st_tensor_info_t *wi = wubumm_st_find(st, argv[2]);
    if (!wi || wi->ndim != 2) { fprintf(stderr, "weight tensor missing or not 2-D\n"); return 2; }
    int64_t rows_total = wi->shape[0], K = wi->shape[1];
    if (N > rows_total) N = (int)rows_total;
    const int8_t *wq = (const int8_t *)wubumm_st_get_raw(st, argv[2], ST_DTYPE_I8);
    const float *scale = (const float *)wubumm_st_get_raw(st, argv[3], ST_DTYPE_F32);
    if (!wq || !scale) { fprintf(stderr, "cannot read I8/F32 tensors\n"); return 2; }

    printf("shape: M=%d N=%d K=%lld   (%s)\n", M, N, (long long)K, argv[2]);
    printf("weight bytes held: fused INT8 = %.1f MB   f16 = %.1f MB   f32 = %.1f MB\n",
           (double)N * K / 1e6, (double)N * K * 2 / 1e6, (double)N * K * 4 / 1e6);

    float *A = malloc(sizeof(float) * (size_t)M * K);
    float *Ar = malloc(sizeof(float) * (size_t)M * K);
    float *wf = malloc(sizeof(float) * (size_t)N * K);
    uint16_t *wh = malloc(sizeof(uint16_t) * (size_t)N * K);
    uint32_t *packed = calloc(((size_t)N * K + 3) / 4, sizeof(uint32_t));
    float *C_i8 = malloc(sizeof(float) * (size_t)M * N);
    float *C_f16 = malloc(sizeof(float) * (size_t)M * N);
    if (!A || !Ar || !wf || !wh || !packed || !C_i8 || !C_f16) return 2;

    for (size_t i = 0; i < (size_t)M * K; i++) A[i] = fr();
    memcpy(Ar, A, sizeof(float) * (size_t)M * K);
    wubumm_convrot_rotate_rows(Ar, M, K);      /* the fold: rotate activations once */

    /* f16 arm needs the weight rotated+dequantised, exactly like the live host path */
    for (int n = 0; n < N; n++) {
        float s = scale[n];
        float *row = wf + (size_t)n * K;
        for (int64_t k = 0; k < K; k++) row[k] = (float)wq[(size_t)n * K + k] * s;
        wubumm_convrot_rotate_rows(row, 1, K);
        for (int64_t k = 0; k < K; k++) wh[(size_t)n * K + k] = f2h(row[k]);
    }
    for (int n = 0; n < N; n++)
        for (int64_t k = 0; k < K; k++)
            packed[((size_t)n * K + k) / 4] |= (uint32_t)(uint8_t)wq[(size_t)n * K + k] << (8 * (k % 4));

    wubumm_gpu_t *gpu = wubumm_gpu_create();
    wubumm_vk_ctx_t *vk = wubumm_gpu_get_vk(gpu);
    if (!vk) { fprintf(stderr, "no vulkan context\n"); return 2; }

    wubumm_vk_buf_t *bA  = wubumm_vk_buf_create(vk, sizeof(float) * (size_t)M * K, 1);
    wubumm_vk_buf_t *bAr = wubumm_vk_buf_create(vk, sizeof(float) * (size_t)M * K, 1);
    wubumm_vk_buf_t *bAh = wubumm_vk_buf_create(vk, sizeof(uint16_t) * (size_t)M * K, 1);
    wubumm_vk_buf_t *bB  = wubumm_vk_buf_create(vk, sizeof(uint32_t) * ((size_t)N * K + 3) / 4, 1);
    wubumm_vk_buf_t *bS  = wubumm_vk_buf_create(vk, sizeof(float) * N, 1);
    wubumm_vk_buf_t *bWh = wubumm_vk_buf_create(vk, sizeof(uint16_t) * (size_t)N * K, 1);
    wubumm_vk_buf_t *bC1 = wubumm_vk_buf_create(vk, sizeof(float) * (size_t)M * N, 1);
    wubumm_vk_buf_t *bC2 = wubumm_vk_buf_create(vk, sizeof(float) * (size_t)M * N, 1);
    if (!bA || !bAr || !bAh || !bB || !bS || !bWh || !bC1 || !bC2) { fprintf(stderr, "alloc failed\n"); return 2; }

    wubumm_vk_buf_upload(vk, bA, A, sizeof(float) * (size_t)M * K);
    wubumm_vk_buf_upload(vk, bAr, Ar, sizeof(float) * (size_t)M * K);
    wubumm_vk_buf_upload(vk, bB, packed, sizeof(uint32_t) * ((size_t)N * K + 3) / 4);
    wubumm_vk_buf_upload(vk, bS, scale, sizeof(float) * N);
    wubumm_vk_buf_upload(vk, bWh, wh, sizeof(uint16_t) * (size_t)N * K);
    wubumm_vk_wait_uploads(vk);
    if (wubumm_vk_f32_to_f16(vk, bAh, bA, (uint32_t)((size_t)M * K)) != 0) {
        fprintf(stderr, "f32_to_f16 failed\n"); return 2;
    }

    /* ---- fused INT8 arm ---- */
    int rc1 = wubumm_vk_gemm_i8_rb(vk, bAr, bB, bS, bC1, (uint32_t)M, (uint32_t)N, (uint32_t)K);
    if (rc1 != 0) { fprintf(stderr, "gemm_i8_rb returned %d\n", rc1); return 2; }
    wubumm_vk_buf_download(vk, bC1, C_i8, sizeof(float) * (size_t)M * N);

    /* ---- live f16 coopmat arm ---- */
    int rc2 = wubumm_vk_gemm_coopmat_v6(vk, bC2, bAh, bWh, (uint32_t)M, (uint32_t)N, (uint32_t)K);
    if (rc2 != 0) { fprintf(stderr, "coopmat_v6 returned %d\n", rc2); return 2; }
    wubumm_vk_buf_download(vk, bC2, C_f16, sizeof(float) * (size_t)M * N);

    /* ---- double reference ---- */
    double n1 = 0, n2 = 0, dref = 0, mx1 = 0, mx2 = 0;
    double dot12 = 0, m1 = 0, m2 = 0;
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double ref = 0.0;
            /* wf is the dequantised, ROTATED weight -- i.e. R(Wq). Both GPU arms compute A*R(Wq)^T, the INT8 one via
             * the fold R(A)*Wq^T, so the reference must be the rotated matrix. Using the raw int8 here (as this bench
             * first did) compares a rotated product against an unrotated one and reports rel_L2 ~1.4 for two arms that
             * actually agree to 4e-8. */
            for (int64_t k = 0; k < K; k++) ref += (double)A[(size_t)m * K + k] * (double)wf[(size_t)n * K + k];
            double e1 = (double)C_i8[(size_t)m * N + n] - ref;
            double e2 = (double)C_f16[(size_t)m * N + n] - ref;
            n1 += e1 * e1; n2 += e2 * e2; dref += ref * ref;
            if (fabs(e1) > mx1) mx1 = fabs(e1);
            if (fabs(e2) > mx2) mx2 = fabs(e2);
            dot12 += (double)C_i8[(size_t)m * N + n] * (double)C_f16[(size_t)m * N + n];
            m1 += (double)C_i8[(size_t)m * N + n] * (double)C_i8[(size_t)m * N + n];
            m2 += (double)C_f16[(size_t)m * N + n] * (double)C_f16[(size_t)m * N + n];
        }
    double rms_ref = sqrt(dref / ((double)M * N));
    printf("accuracy vs A*R(Wq)^T in double (what both arms implement):\n");
    printf("  fused INT8 : rel_L2 %.3e  max|d| %.3e\n", sqrt(n1 / dref), mx1);
    printf("  f16 coopmat: rel_L2 %.3e  max|d| %.3e\n", sqrt(n2 / dref), mx2);
    printf("  cos(INT8, f16) = %.9f   rms(ref) %.4e\n", dot12 / (sqrt(m1) * sqrt(m2)), rms_ref);

    /* ---- timing (5 reps each, alternating to share thermal conditions) ---- */
    double t_i8 = 0, t_f16 = 0;
    for (int r = 0; r < 5; r++) {
        double t0 = now_ms();
        wubumm_vk_gemm_i8_rb(vk, bAr, bB, bS, bC1, (uint32_t)M, (uint32_t)N, (uint32_t)K);
        double t1 = now_ms();
        wubumm_vk_gemm_coopmat_v6(vk, bC2, bAh, bWh, (uint32_t)M, (uint32_t)N, (uint32_t)K);
        double t2 = now_ms();
        t_i8 += t1 - t0; t_f16 += t2 - t1;
    }
    t_i8 /= 5.0; t_f16 /= 5.0;
    double flops = 2.0 * M * N * (double)K;
    printf("latency (5 reps, mean):\n");
    printf("  fused INT8 : %.3f ms  (%.1f GFLOP/s)\n", t_i8, flops / t_i8 / 1e6);
    printf("  f16 coopmat: %.3f ms  (%.1f GFLOP/s)\n", t_f16, flops / t_f16 / 1e6);
    printf("  INT8/f16 latency ratio %.3f ( <1 means INT8 is faster )\n", t_i8 / t_f16);

    free(A); free(Ar); free(wf); free(wh); free(packed); free(C_i8); free(C_f16);
    wubumm_st_close(st);
    return 0;
}
