/* tools/bench_i8cm.c — numeric gate + throughput for the int8 cooperative-matrix GEMM
 * (src/vulkan/gemm_coopmat_i8.comp, wrapper wubumm_vk_gemm_coopmat_i8).
 *
 * Two questions, both answered against the same data:
 *   1. Is it right? Sampled rows and columns (including the last column, to catch tile-edge mistakes) are compared
 *      against a double-precision reference computed on the CPU from the same int8 bytes. Gates: rel_L2 < 1e-6,
 *      cos >= 0.999999, max_abs <= 1e-3 (integers, so the only error is float rounding of the accumulator).
 *   2. Is it faster than the f16 path it would replace? The f16 kernel is timed on the identical shape with the
 *      same values widened to f16, so the comparison isolates the kernel.
 *
 * usage: bench_i8cm [M N K]      (defaults: 2048 5376 14336 — H3 fc2's orientation)
 */
#define _GNU_SOURCE 1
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
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER c;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / (double)freq.QuadPart;
}
static uint32_t rs = 0x9E3779B9u;
static uint32_t ur(void) {
    rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5;
    return rs;
}

int main(int argc, char **argv) {
    uint32_t M = 2048, N = 5376, K = 14336;
    if (argc >= 4) { M = (uint32_t)atoi(argv[1]); N = (uint32_t)atoi(argv[2]); K = (uint32_t)atoi(argv[3]); }

    wubumm_gpu_t *gpu = wubumm_gpu_create();
    wubumm_vk_ctx_t *vk = wubumm_gpu_get_vk(gpu);
    if (!vk) { fprintf(stderr, "no vulkan context\n"); return 2; }

    /* Deterministic decode: K = 32, W = identity (W[n][k] = (k == n)), A[m][k] = m*100 + k. Then C must equal
     * A's first 16 columns, so a wrong answer says exactly which side (row or column) is mis-mapped. */
    if (getenv("I8CM_DEBUG")) {
        const uint32_t m = 16, n = 16, k = 32;
        int8_t *Ad = malloc((size_t)m * k), *Wd = malloc((size_t)n * k);
        int32_t *Cd = malloc(sizeof(int32_t) * (size_t)m * n);
        for (uint32_t r = 0; r < m; r++)
            for (uint32_t c = 0; c < k; c++) Ad[(size_t)r * k + c] = (int8_t)(r * 100u + c);
        for (uint32_t r = 0; r < n; r++)
            for (uint32_t c = 0; c < k; c++) Wd[(size_t)r * k + c] = (int8_t)(c == r ? 1 : 0);
        wubumm_vk_buf_t *dA = wubumm_vk_buf_create(vk, (size_t)m * k, 0);
        wubumm_vk_buf_t *dW = wubumm_vk_buf_create(vk, (size_t)n * k, 0);
        wubumm_vk_buf_t *dC = wubumm_vk_buf_create(vk, sizeof(int32_t) * (size_t)m * n, 0);
        if (!dA || !dW || !dC) { fprintf(stderr, "debug alloc failed\n"); return 2; }
        wubumm_vk_buf_upload(vk, dA, Ad, (size_t)m * k);
        wubumm_vk_buf_upload(vk, dW, Wd, (size_t)n * k);
        wubumm_vk_wait_uploads(vk);
        int rcp = wubumm_vk_gemm_coopmat_i8_probe(vk, dC, dA, dW, m, n, k);
        printf("debug probe rc=%d (expect 0)\n", rcp);
        if (rcp == 0) {
            wubumm_vk_buf_download(vk, dC, Cd, sizeof(int32_t) * (size_t)m * n);
            int wrong = 0;
            for (uint32_t r = 0; r < m; r++) {
                for (uint32_t c = 0; c < n; c++) {
                    int expect = (int)(r * 100u + c);
                    if (Cd[(size_t)r * n + c] != expect) wrong++;
                    if (r < 4 && c < 6) printf("  C[%u][%u]=%d (expect %d)\n", r, c, Cd[(size_t)r * n + c], expect);
                }
            }
            printf("debug: %d/%u elements wrong\n", wrong, m * n);
        }
        return 0;
    }

    printf("shape: M=%u N=%u K=%u\n", M, N, K);
    wubumm_vk_dump_coopmat_props(vk);

    int8_t *A = malloc((size_t)M * K);
    int8_t *W = malloc((size_t)N * K);
    float *C = malloc(sizeof(float) * (size_t)M * N);
    if (!A || !W || !C) { fprintf(stderr, "host alloc failed\n"); return 2; }
    for (size_t i = 0; i < (size_t)M * K; i++) A[i] = (int8_t)((int)(ur() % 255u) - 127);
    for (size_t i = 0; i < (size_t)N * K; i++) W[i] = (int8_t)((int)(ur() % 255u) - 127);

    wubumm_vk_buf_t *bA = wubumm_vk_buf_create(vk, (size_t)M * K, 0);
    wubumm_vk_buf_t *bW = wubumm_vk_buf_create(vk, (size_t)N * K, 0);
    wubumm_vk_buf_t *bC = wubumm_vk_buf_create(vk, sizeof(float) * (size_t)M * N, 0);
    if (!bA || !bW || !bC) { fprintf(stderr, "VRAM alloc failed\n"); return 2; }
    wubumm_vk_buf_upload(vk, bA, A, (size_t)M * K);
    wubumm_vk_buf_upload(vk, bW, W, (size_t)N * K);
    wubumm_vk_wait_uploads(vk);

    int rc = getenv("H3_BENCH_F16ONLY") ? -99 : wubumm_vk_gemm_coopmat_i8(vk, bC, bA, bW, M, N, K);
    if (rc != 0) { printf("int8 coopmat rc=%d (skipping to f16 bench)\n", rc); goto bench16; }
    wubumm_vk_buf_download(vk, bC, C, sizeof(float) * (size_t)M * N);

    /* ---- numeric gate against a double reference over a row/column sample ---- */
    const uint32_t rows[] = { 0, 1, 15, 16, 17, 31, 32, 33, 63, M - 1 };
    const uint32_t cols[] = { 0, 1, 15, 16, 17, 31, 32, 63, 64, 127, N - 1 };
    double worst_rel = 0.0, worst_abs = 0.0, cos_num = 0.0, cos_dn = 0.0, cos_dd = 0.0;
    int samples = 0, bad = 0;
    for (size_t ri = 0; ri < sizeof rows / sizeof rows[0]; ri++) {
        uint32_t m = rows[ri];
        for (size_t ci = 0; ci < sizeof cols / sizeof cols[0]; ci++) {
            uint32_t n = cols[ci];
            double ref = 0.0;
            const int8_t *arow = A + (size_t)m * K;
            const int8_t *wrow = W + (size_t)n * K;
            for (uint32_t k = 0; k < K; k++) ref += (double)arow[k] * (double)wrow[k];
            double got = (double)C[(size_t)m * N + n];
            double d = fabs(got - ref);
            double rel = d / (fabs(ref) + 1e-12);
            if (rel > worst_rel) worst_rel = rel;
            if (d > worst_abs) worst_abs = d;
            cos_num += got * ref;
            cos_dn += got * got;
            cos_dd += ref * ref;
            samples++;
            if (rel >= 1e-6) {
                bad++;
                if (bad <= 4) printf("  MISMATCH m=%u n=%u ref=%.1f got=%.1f rel=%.2e\n", m, n, ref, got, rel);
            }
        }
    }
    double cos = cos_num / (sqrt(cos_dn) * sqrt(cos_dd) + 1e-30);
    printf("numeric: %d samples, %d bad, worst rel %.3e, worst abs %.3e, cos %.9f\n",
           samples, bad, worst_rel, worst_abs, cos);
    int pass = (bad == 0) && (cos >= 0.999999) && (worst_abs <= 1e-3);
    printf("GATE %s\n", pass ? "PASS" : "FAIL");

    if (M <= 128 && N <= 128) {
        printf("dump (got / ref) rows 0..5, cols 0..5:\n");
        for (uint32_t m = 0; m < 6; m++) {
            for (uint32_t n = 0; n < 6; n++) {
                double ref = 0.0;
                for (uint32_t k = 0; k < K; k++) ref += (double)A[(size_t)m * K + k] * (double)W[(size_t)n * K + k];
                printf("%10.0f/%-10.0f ", (double)C[(size_t)m * N + n], ref);
            }
            printf("\n");
        }
    }

    /* ---- diagnostic: the single-tile int8 kernel, int32 output, no staging ---- */
    {
        int32_t *Ci = malloc(sizeof(int32_t) * (size_t)M * N);
        wubumm_vk_buf_t *bCi = wubumm_vk_buf_create(vk, sizeof(int32_t) * (size_t)M * N, 0);
        if (Ci && bCi && wubumm_vk_gemm_coopmat_i8_probe(vk, bCi, bA, bW, M, N, K) == 0) {
            wubumm_vk_buf_download(vk, bCi, Ci, sizeof(int32_t) * (size_t)M * N);
            int pbad = 0;
            double pn = 0.0, pdn = 0.0, pdd = 0.0, pabs = 0.0;
            for (uint32_t m = 0; m < M; m += 7) {
                for (uint32_t n = 0; n < N; n += 5) {
                    double ref = 0.0;
                    for (uint32_t k = 0; k < K; k++)
                        ref += (double)A[(size_t)m * K + k] * (double)W[(size_t)n * K + k];
                    double got = (double)Ci[(size_t)m * N + n];
                    pn += got * ref; pdn += got * got; pdd += ref * ref;
                    if (fabs(got - ref) > pabs) pabs = fabs(got - ref);
                    if (fabs(got - ref) > 1.0) pbad++;
                }
            }
            printf("probe(single tile): bad %d, max_abs %.1f, cos %.9f\n", pbad, pabs,
                   pn / (sqrt(pdn) * sqrt(pdd) + 1e-30));
        } else {
            printf("probe(single tile): not run (shape or VRAM)\n");
        }
        free(Ci);
    }

    /* ---- throughput: int8 kernel vs the f16 kernel on the same shape ---- */
    double best8 = 1e30;
    for (int r = 0; r < 3; r++) {
        double t0 = now_ms();
        if (wubumm_vk_gemm_coopmat_i8(vk, bC, bA, bW, M, N, K) != 0) break;
        double dt = now_ms() - t0;
        if (dt < best8) best8 = dt;
    }
    double flops = 2.0 * M * N * (double)K;

bench16: best8 = 1e30;
    uint16_t *Ah = malloc(sizeof(uint16_t) * (size_t)M * K);
    uint16_t *Wh = malloc(sizeof(uint16_t) * (size_t)N * K);
    for (size_t i = 0; i < (size_t)M * K; i++) Ah[i] = f2h((float)A[i]);
    for (size_t i = 0; i < (size_t)N * K; i++) Wh[i] = f2h((float)W[i]);
    wubumm_vk_buf_t *hA = wubumm_vk_buf_create(vk, sizeof(uint16_t) * (size_t)M * K, 0);
    wubumm_vk_buf_t *hW = wubumm_vk_buf_create(vk, sizeof(uint16_t) * (size_t)N * K, 0);
    double best16 = -1.0;
    if (hA && hW) {
        wubumm_vk_buf_upload(vk, hA, Ah, sizeof(uint16_t) * (size_t)M * K);
        wubumm_vk_buf_upload(vk, hW, Wh, sizeof(uint16_t) * (size_t)N * K);
        wubumm_vk_wait_uploads(vk);
        wubumm_vk_gemm_force(0);
        best16 = 1e30;
        int reps = getenv("H3_BENCH_REPS") ? atoi(getenv("H3_BENCH_REPS")) : 3;
        for (int r = 0; r < reps; r++) {
            double t0 = now_ms();
            if (wubumm_vk_gemm_coopmat_v6(vk, bC, hA, hW, M, N, K) != 0) { best16 = -1.0; break; }
            double dt = now_ms() - t0;
            if (dt < best16) best16 = dt;
        }
    }

    printf("int8 coopmat: %8.3f ms  %9.1f GFLOP/s  (%.2f GB/s of int8 operands)\n", best8,
           flops / best8 / 1e6, ((double)M * K + (double)N * K) / best8 / 1e6);
    if (best16 > 0.0)
        printf("f16  coopmat: %8.3f ms  %9.1f GFLOP/s   int8/f16 latency ratio %.3f (<1 means int8 is faster)\n",
               best16, flops / best16 / 1e6, best8 / best16);
    else
        printf("f16  coopmat: unavailable for this shape\n");

    free(A); free(W); free(C); free(Ah); free(Wh);
    return pass ? 0 : 1;
}
