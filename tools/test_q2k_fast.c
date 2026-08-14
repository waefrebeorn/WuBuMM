/*
 * tools/test_q2k_fast.c — test Q2_K quantized GEMV vs FP32 reference.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#include "wubumm_q2k_fast.h"
#include "wubumm_q2k.h"

static int fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("  FAIL: %s\n", msg); fail++; } } while(0)

/* Reference: dequantize to FP32, then compute dot product */
static void ref_gemv(const uint8_t *W_q2k, const float *x, float *y, int M, int K) {
    int blocks_per_row = K / 256;
    for (int m = 0; m < M; m++) {
        double acc = 0;
        const uint8_t *row = W_q2k + (size_t)m * blocks_per_row * 84;
        for (int blk = 0; blk < blocks_per_row; blk++) {
            const uint8_t *block = row + (size_t)blk * 84;
            float w[256];
            wubumm_q2k_dequantize_block(block, w);
            int base = blk * 256;
            for (int i = 0; i < 256; i++)
                acc += (double)w[i] * (double)x[base + i];
        }
        y[m] = (float)acc;
    }
}

static void test_correctness(void) {
    printf("-- Q2_K quantized GEMV correctness --\n");
    int M = 64, K = 1024;  /* 4 blocks per row */
    int blocks_per_row = K / 256;
    size_t w_size = (size_t)M * blocks_per_row * 84;

    uint8_t *W_q2k = (uint8_t *)malloc(w_size);
    float *x = (float *)malloc((size_t)K * sizeof(float));
    float *y_quant = (float *)malloc((size_t)M * sizeof(float));
    float *y_int = (float *)malloc((size_t)M * sizeof(float));
    float *y_ref = (float *)malloc((size_t)M * sizeof(float));

    /* Generate random Q2_K weights */
    srand(42);
    for (size_t i = 0; i < w_size; i++) W_q2k[i] = (uint8_t)(rand() & 0xFF);
    /* Set d and dmin to reasonable values */
    for (int m = 0; m < M; m++) {
        for (int blk = 0; blk < blocks_per_row; blk++) {
            uint8_t *block = W_q2k + (size_t)m * blocks_per_row * 84 + (size_t)blk * 84;
            /* d = 1.0 (FP16: 0x3C00), dmin = 0.0 (FP16: 0x0000) */
            block[80] = 0x00; block[81] = 0x3C;  /* d = 1.0 */
            block[82] = 0x00; block[83] = 0x00;  /* dmin = 0.0 */
        }
    }
    for (int i = 0; i < K; i++) x[i] = (float)(rand() % 100) / 50.0f - 1.0f;

    /* Reference */
    ref_gemv(W_q2k, x, y_ref, M, K);

    /* Quantized path */
    wubumm_q2k_gemv_quantized(W_q2k, x, y_quant, M, K);

    /* Integer path */
    wubumm_q2k_gemv_integer(W_q2k, x, y_int, M, K);

    /* Compare */
    float max_diff_quant = 0, max_diff_int = 0;
    float max_rel_quant = 0, max_rel_int = 0;
    for (int m = 0; m < M; m++) {
        float dq = fabsf(y_quant[m] - y_ref[m]);
        float di = fabsf(y_int[m] - y_ref[m]);
        if (dq > max_diff_quant) max_diff_quant = dq;
        if (di > max_diff_int) max_diff_int = di;
        float ref_abs = fabsf(y_ref[m]);
        if (ref_abs > 0.01f) {
            float rq = dq / ref_abs;
            float ri = di / ref_abs;
            if (rq > max_rel_quant) max_rel_quant = rq;
            if (ri > max_rel_int) max_rel_int = ri;
        }
    }
    printf("  quantized: max abs diff = %.6e, max rel diff = %.6e\n", max_diff_quant, max_rel_quant);
    printf("  integer:   max abs diff = %.6e, max rel diff = %.6e\n", max_diff_int, max_rel_int);

    /* Q2_K has inherent quantization error, so we allow some tolerance */
    CHECK(max_rel_quant < 0.05f, "quantized path within 5% of FP32 ref");
    CHECK(max_rel_int < 0.05f, "integer path within 5% of FP32 ref");

    free(W_q2k); free(x); free(y_quant); free(y_int); free(y_ref);
}

static void test_speed(void) {
    printf("-- Q2_K GEMV speed comparison --\n");
    int M = 512, K = 4096;  /* 16 blocks per row */
    int blocks_per_row = K / 256;
    size_t w_size = (size_t)M * blocks_per_row * 84;

    uint8_t *W_q2k = (uint8_t *)malloc(w_size);
    float *x = (float *)malloc((size_t)K * sizeof(float));
    float *y = (float *)malloc((size_t)M * sizeof(float));

    srand(123);
    for (size_t i = 0; i < w_size; i++) W_q2k[i] = (uint8_t)(rand() & 0xFF);
    for (int m = 0; m < M; m++) {
        for (int blk = 0; blk < blocks_per_row; blk++) {
            uint8_t *block = W_q2k + (size_t)m * blocks_per_row * 84 + (size_t)blk * 84;
            block[80] = 0x00; block[81] = 0x3C;
            block[82] = 0x00; block[83] = 0x00;
        }
    }
    for (int i = 0; i < K; i++) x[i] = (float)(rand() % 100) / 50.0f - 1.0f;

    int N = 50;
    clock_t t0, t1;

    /* Quantized path */
    t0 = clock();
    for (int n = 0; n < N; n++)
        wubumm_q2k_gemv_quantized(W_q2k, x, y, M, K);
    t1 = clock();
    double t_quant = (double)(t1 - t0) / CLOCKS_PER_SEC;

    /* Integer path */
    t0 = clock();
    for (int n = 0; n < N; n++)
        wubumm_q2k_gemv_integer(W_q2k, x, y, M, K);
    t1 = clock();
    double t_int = (double)(t1 - t0) / CLOCKS_PER_SEC;

    /* FP32 reference */
    float *w_f32 = (float *)malloc((size_t)M * K * sizeof(float));
    for (int m = 0; m < M; m++) {
        for (int blk = 0; blk < blocks_per_row; blk++) {
            float w[256];
            wubumm_q2k_dequantize_block(W_q2k + (size_t)m * blocks_per_row * 84 + (size_t)blk * 84, w);
            memcpy(w_f32 + (size_t)m * K + blk * 256, w, 256 * sizeof(float));
        }
    }
    t0 = clock();
    for (int n = 0; n < N; n++) {
        for (int m = 0; m < M; m++) {
            double acc = 0;
            for (int k = 0; k < K; k++)
                acc += (double)w_f32[(size_t)m * K + k] * (double)x[k];
            y[m] = (float)acc;
        }
    }
    t1 = clock();
    double t_fp32 = (double)(t1 - t0) / CLOCKS_PER_SEC;

    printf("  FP32 ref:  %.3f ms (%d iters, M=%d, K=%d)\n", t_fp32*1000, N, M, K);
    printf("  quantized: %.3f ms (%.2fx vs FP32)\n", t_quant*1000, t_fp32/t_quant);
    printf("  integer:   %.3f ms (%.2fx vs FP32)\n", t_int*1000, t_fp32/t_int);
    printf("  memory: Q2_K = %.1f MB, FP32 = %.1f MB (%.1fx less)\n",
           (double)w_size/1e6, (double)M*K*4/1e6, (double)(M*K*4)/(double)w_size);

    free(W_q2k); free(x); free(y); free(w_f32);
}

int main(void) {
    printf("=== WuBuMM Q2_K quantized GEMV tests ===\n");
    test_correctness();
    test_speed();
    printf("\n=== %s ===\n", fail ? "SOME FAILED" : "ALL PASSED");
    return fail ? 1 : 0;
}
