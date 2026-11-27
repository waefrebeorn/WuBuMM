/* test_gated_delta.c — unit test for Gated DeltaNet kernel */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#include "wubumm_gated_delta.h"

/* Qwen3.5-0.8B linear attn layer dimensions */
#define HIDDEN      1024
#define NUM_KV_QH   16   /* num_key_heads = num_value_heads for linear */
#define QK_HD       128  /* linear_key_head_dim */
#define V_HD        128  /* linear_value_head_dim */
#define GATE_DIM    (NUM_KV_QH * V_HD)  /* 2048 */

int main(void) {
    srand(42);

    /* Allocate weights (random init for test) */
    float *wq = (float*)malloc(NUM_KV_QH * QK_HD * HIDDEN * sizeof(float));
    float *wk = (float*)malloc(NUM_KV_QH * QK_HD * HIDDEN * sizeof(float));
    float *wv = (float*)malloc(NUM_KV_QH * V_HD * HIDDEN * sizeof(float));
    float *w_gate = (float*)malloc(GATE_DIM * HIDDEN * sizeof(float));
    float *w_beta = (float*)malloc(GATE_DIM * HIDDEN * sizeof(float));
    float *w_alpha = (float*)malloc(NUM_KV_QH * HIDDEN * sizeof(float));
    float *A_log = (float*)malloc(NUM_KV_QH * sizeof(float));
    float *dt_bias = (float*)malloc(NUM_KV_QH * sizeof(float));
    float *out_proj = (float*)malloc(HIDDEN * GATE_DIM * sizeof(float));
    float *norm_weight = (float*)malloc(V_HD * sizeof(float));

    /* Init with small random values */
    size_t n_wq = NUM_KV_QH * QK_HD * HIDDEN;
    for (size_t i = 0; i < n_wq; i++) wq[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;
    for (size_t i = 0; i < n_wq; i++) wk[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;
    for (size_t i = 0; i < NUM_KV_QH * V_HD * HIDDEN; i++) wv[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;
    for (size_t i = 0; i < GATE_DIM * HIDDEN; i++) w_gate[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;
    for (size_t i = 0; i < GATE_DIM * HIDDEN; i++) w_beta[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;
    for (size_t i = 0; i < NUM_KV_QH * HIDDEN; i++) w_alpha[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;
    for (int i = 0; i < NUM_KV_QH; i++) A_log[i] = 1.0f + (float)rand()/RAND_MAX * 3.0f;
    for (int i = 0; i < NUM_KV_QH; i++) dt_bias[i] = 1.0f;
    for (size_t i = 0; i < HIDDEN * GATE_DIM; i++) out_proj[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;
    for (int i = 0; i < V_HD; i++) norm_weight[i] = 1.0f;

    /* Allocate state + scratch */
    int state_sz = gated_delta_state_size(NUM_KV_QH, V_HD, QK_HD);
    float *S = (float*)calloc(state_sz, sizeof(float));
    float *x = (float*)malloc(HIDDEN * sizeof(float));
    float *out = (float*)malloc(HIDDEN * sizeof(float));

    int scratch_sz = NUM_KV_QH * QK_HD + NUM_KV_QH * QK_HD + NUM_KV_QH * V_HD + GATE_DIM + NUM_KV_QH * V_HD + V_HD + V_HD;
    float *scratch = (float*)malloc(scratch_sz * sizeof(float));
    float *q_buf = scratch;
    float *k_buf = q_buf + NUM_KV_QH * QK_HD;
    float *v_buf = k_buf + NUM_KV_QH * QK_HD;
    float *gate_buf = v_buf + NUM_KV_QH * V_HD;
    float *beta_buf = gate_buf + GATE_DIM;

    /* Generate random input */
    for (int i = 0; i < HIDDEN; i++) x[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.1f;

    /* Run forward for 1 token */
    printf("[test] Gated DeltaNet kernel: hidden=%d, heads=%d, qk_hd=%d, v_hd=%d\n",
           HIDDEN, NUM_KV_QH, QK_HD, V_HD);
    printf("[test] state size: %d floats (%.1f MB)\n", state_sz, state_sz * 4.0f / 1e6f);

    clock_t t0 = clock();
    gated_delta_forward(x, S, out,
        wq, wk, wv, w_gate, w_beta, w_alpha,
        A_log, dt_bias, out_proj, norm_weight,
        q_buf, k_buf, v_buf, gate_buf, beta_buf,
        HIDDEN, NUM_KV_QH, QK_HD, V_HD, GATE_DIM);
    clock_t t1 = clock();

    /* Check output is finite */
    float maxv = 0, sum = 0;
    int finite = 1;
    for (int i = 0; i < HIDDEN; i++) {
        if (!isfinite(out[i])) { finite = 0; break; }
        if (fabsf(out[i]) > maxv) maxv = fabsf(out[i]);
        sum += out[i] * out[i];
    }
    float rms = sqrtf(sum / HIDDEN);

    printf("[test] output: maxabs=%.4f rms=%.4f all_finite=%d\n", maxv, rms, finite);
    printf("[test] time: %.3f ms/token\n", 1000.0f * (t1-t0) / CLOCKS_PER_SEC);

    /* Run 10 more tokens to check state doesn't explode */
    for (int t = 1; t < 10; t++) {
        for (int i = 0; i < HIDDEN; i++) x[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.1f;
        gated_delta_forward(x, S, out,
            wq, wk, wv, w_gate, w_beta, w_alpha,
            A_log, dt_bias, out_proj, norm_weight,
            q_buf, k_buf, v_buf, gate_buf, beta_buf,
            HIDDEN, NUM_KV_QH, QK_HD, V_HD, GATE_DIM);
    }
    maxv = 0; sum = 0; finite = 1;
    for (int i = 0; i < HIDDEN; i++) {
        if (!isfinite(out[i])) { finite = 0; break; }
        if (fabsf(out[i]) > maxv) maxv = fabsf(out[i]);
        sum += out[i] * out[i];
    }
    rms = sqrtf(sum / HIDDEN);
    printf("[test] after 10 tokens: maxabs=%.4f rms=%.4f all_finite=%d\n", maxv, rms, finite);

    /* Check state doesn't explode */
    float s_max = 0, s_sum = 0;
    for (int i = 0; i < state_sz; i++) {
        if (fabsf(S[i]) > s_max) s_max = fabsf(S[i]);
        s_sum += S[i] * S[i];
    }
    printf("[test] state: maxabs=%.4f rms=%.6f\n", s_max, sqrtf(s_sum / state_sz));

    printf("[test] %s\n", (finite && rms > 0.001f && rms < 100.0f) ? "PASS ✓" : "FAIL ✗");

    free(wq); free(wk); free(wv); free(w_gate); free(w_beta); free(w_alpha);
    free(A_log); free(dt_bias); free(out_proj); free(norm_weight);
    free(S); free(x); free(out); free(scratch);
    return (finite && rms > 0.001f && rms < 100.0f) ? 0 : 1;
}
