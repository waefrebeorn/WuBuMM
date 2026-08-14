/* test_q2k.c — verify native Q2_K GEMV against dequantized reference */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include "wubumm_q2k.h"

static float fp32_to_fp16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign = (u >> 31) & 1;
    int32_t exp = ((u >> 23) & 0xFF) - 127;
    uint32_t mant = u & 0x7FFFFF;
    uint16_t h;
    if (exp > 15) h = (uint16_t)((sign << 15) | 0x7C00); /* inf */
    else if (exp < -14) h = (uint16_t)(sign << 15); /* zero */
    else h = (uint16_t)((sign << 15) | ((exp + 15) << 10) | (mant >> 13));
    return h;
}

/* Create a test Q2_K block with proper format */
static void make_test_block(uint8_t *block, float d_val, float dmin_val) {
    memset(block, 0, Q2K_BLOCK_SIZE);
    /* scales: 16 bytes. Set each to 0x11 (dl_scale=1, ml_scale=1) */
    for (int i = 0; i < 16; i++) block[i] = 0x11;
    /* qs: 64 bytes. Set alternating pattern 0x55 = 01,01,01,01 -> q=1 */
    for (int i = 0; i < 64; i++) block[16+i] = 0x55;
    /* d, dmin: FP16 */
    uint16_t d_raw = fp32_to_fp16(d_val);
    uint16_t dmin_raw = fp32_to_fp16(dmin_val);
    block[80] = d_raw & 0xFF; block[81] = (d_raw >> 8) & 0xFF;
    block[82] = dmin_raw & 0xFF; block[83] = (dmin_raw >> 8) & 0xFF;
}

int main(void){
    printf("=== Q2_K native GEMV test ===\n");

    /* Test 1: Dequantize block correctness */
    {
        uint8_t block[Q2K_BLOCK_SIZE];
        make_test_block(block, 1.0f, 0.0f);
        float dequant[Q2K_QUANTS_PER_BLOCK];
        wubumm_q2k_dequantize_block(block, dequant);
        /* Expected: d=1.0, scale=1, q=1 -> w = 1.0*1*1 - 0.0*1 = 1.0 */
        double maxd = 0;
        for (int i = 0; i < Q2K_QUANTS_PER_BLOCK; i++){
            double d = fabs(dequant[i] - 1.0f);
            if (d > maxd) maxd = d;
        }
        printf("Dequantize block (d=1,dmin=0,q=1,scale=1): maxdiff=%e %s\n",
               maxd, maxd < 1e-6 ? "PASS" : "FAIL");
        printf("  First 4 values: %f %f %f %f (expected 1.0)\n",
               dequant[0], dequant[1], dequant[2], dequant[3]);
    }

    /* Test 2: Native Q2_K GEMV vs dequantized GEMV */
    {
        const int M = 64, K = 1024;
        int blocks_per_row = K / Q2K_QUANTS_PER_BLOCK;
        size_t w_sz = (size_t)M * blocks_per_row * Q2K_BLOCK_SIZE;
        uint8_t *W_q2k = malloc(w_sz);
        float *W_fp32 = malloc((size_t)M * K * sizeof(float));
        float *x = malloc((size_t)K * sizeof(float));
        float *y_q2k = malloc((size_t)M * sizeof(float));
        float *y_fp32 = malloc((size_t)M * sizeof(float));

        srand(123);
        for (int m = 0; m < M; m++) {
            for (int blk = 0; blk < blocks_per_row; blk++) {
                uint8_t *block = W_q2k + (m * blocks_per_row + blk) * Q2K_BLOCK_SIZE;
                for (int i = 0; i < 16; i++) block[i] = (uint8_t)(rand() & 0xFF);
                for (int i = 0; i < 64; i++) block[16+i] = (uint8_t)(rand() & 0xFF);
                float d = (float)(rand()%100)/50.0f + 0.01f;
                float dmin = (float)(rand()%100)/100.0f - 0.5f;
                uint16_t d_raw = fp32_to_fp16(d);
                uint16_t dmin_raw = fp32_to_fp16(dmin);
                block[80] = d_raw & 0xFF; block[81] = (d_raw >> 8) & 0xFF;
                block[82] = dmin_raw & 0xFF; block[83] = (dmin_raw >> 8) & 0xFF;
                wubumm_q2k_dequantize_block(block, W_fp32 + (m*K + blk*Q2K_QUANTS_PER_BLOCK));
            }
        }
        for (int i = 0; i < K; i++) x[i] = (float)(rand()%200-100)/100.0f;

        wubumm_q2k_gemv(W_q2k, x, y_q2k, M, K);

        for (int m = 0; m < M; m++){
            double acc = 0;
            for (int k = 0; k < K; k++) acc += (double)W_fp32[m*K+k] * x[k];
            y_fp32[m] = (float)acc;
        }

        double maxd = 0, rms = 0;
        for (int i = 0; i < M; i++){
            double d = fabs(y_q2k[i] - y_fp32[i]);
            if (d > maxd) maxd = d;
            rms += d*d;
        }
        rms = sqrt(rms / M);
        printf("Native Q2_K GEMV vs FP32 ref: maxdiff=%e rms=%e %s\n",
               maxd, rms, maxd < 0.5f ? "PASS" : "FAIL");

        /* Benchmark */
        int iters = 1000;
        struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); double t0 = ts.tv_sec + ts.tv_nsec/1e9;
        for (int i = 0; i < iters; i++) wubumm_q2k_gemv(W_q2k, x, y_q2k, M, K);
        clock_gettime(CLOCK_MONOTONIC, &ts); double t_q2k = (ts.tv_sec + ts.tv_nsec/1e9 - t0) / iters;

        clock_gettime(CLOCK_MONOTONIC, &ts); t0 = ts.tv_sec + ts.tv_nsec/1e9;
        for (int i = 0; i < iters; i++){
            for (int m = 0; m < M; m++){
                double acc = 0;
                for (int k = 0; k < K; k++) acc += (double)W_fp32[m*K+k] * x[k];
                y_fp32[m] = (float)acc;
            }
        }
        clock_gettime(CLOCK_MONOTONIC, &ts); double t_fp32 = (ts.tv_sec + ts.tv_nsec/1e9 - t0) / iters;

        printf("Q2_K GEMV: %.3f ms, FP32 GEMV: %.3f ms, speedup: %.1fx\n",
               t_q2k*1000, t_fp32*1000, t_fp32/t_q2k);
        printf("Memory: Q2_K = %zu KB, FP32 = %zu KB (%.1fx less)\n",
               w_sz/1024, (size_t)M*K*4/1024, (float)(M*K*4)/(float)w_sz);

        free(W_q2k);free(W_fp32);free(x);free(y_q2k);free(y_fp32);
    }

    printf("=== DONE ===\n");
    return 0;
}
