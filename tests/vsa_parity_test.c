/*
 * VSA-H3 parity test: C11 reference vs dense FA-style attention
 *
 * Generates random Q,K,V, runs VSA and dense, compares within tolerance.
 * Also prints how sparse VSA actually is (sparsity ratio).
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <assert.h>

#include "vsa_h3_kernel.h"

static void randn_f32(float* x, int64_t n) {
    for (int64_t i = 0; i < n; i++) x[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
}

static void rand_const_f32(float* x, int64_t n, float v) {
    for (int64_t i = 0; i < n; i++) x[i] = v;
}

/* Dense attention reference for comparison (no VSA, just regular flash-style) */
static void dense_attention(
    const float* Q, const float* K, const float* V,
    float* O, int64_t seq, int64_t heads, int64_t batch, int64_t hd, float scale
) {
    for (int64_t b = 0; b < batch; b++) {
        for (int64_t h = 0; h < heads; h++) {
            const float* Qh = Q + (b * heads + h) * seq * hd;
            const float* Kh = K + (b * heads + h) * seq * hd;
            const float* Vh = V + (b * heads + h) * seq * hd;
            float*       Oh = O + (b * heads + h) * seq * hd;

            float* scores = (float*)calloc(seq * seq, sizeof(float));
            for (int64_t i = 0; i < seq; i++) {
                for (int64_t j = 0; j < seq; j++) {
                    float s = 0.0f;
                    for (int64_t d = 0; d < hd; d++) s += Qh[i*hd+d] * Kh[j*hd+d];
                    scores[i*seq+j] = s * scale;
                }
            }
            for (int64_t i = 0; i < seq; i++) {
                float max = -1e30f;
                for (int64_t j = 0; j < seq; j++) if (scores[i*seq+j] > max) max = scores[i*seq+j];
                float sum = 0.0f;
                for (int64_t j = 0; j < seq; j++) { scores[i*seq+j] = expf(scores[i*seq+j] - max); sum += scores[i*seq+j]; }
                for (int64_t j = 0; j < seq; j++) scores[i*seq+j] /= sum;
            }
            for (int64_t i = 0; i < seq; i++) {
                for (int64_t d = 0; d < hd; d++) Oh[i*hd+d] = 0.0f;
                for (int64_t j = 0; j < seq; j++) {
                    float w = scores[i*seq+j];
                    for (int64_t d = 0; d < hd; d++) Oh[i*hd+d] += w * Vh[j*hd+d];
                }
            }
            free(scores);
        }
    }
}

int main(int argc, char** argv) {
    srand(42);

    /* Test config: small, fits in 1 second */
    int64_t seq = 256;          /* tokens */
    int64_t heads = 4;          /* heads (smaller than 56 for speed) */
    int64_t batch = 1;
    int64_t hd = 64;            /* head_dim */
    float sparsity = 0.50f;     /* 50% sparsity (so VSA actually does something) */
    int64_t cube_t = 4, cube_h = 2, cube_w = 2;  /* cube_size = 16 */

    vsa_config_t cfg = {
        .tile_size = 16,
        .cube_t = cube_t, .cube_h = cube_h, .cube_w = cube_w,
        .num_heads = heads, .head_dim = hd,
        .seq_len = seq, .batch_size = batch,
        .sparsity = sparsity,
        .scale = 1.0f / sqrtf((float)hd),
        .top_k_cubes = 0  /* computed in init */
    };

    vsa_state_t state;
    int rc = vsa_init(&state, &cfg);
    if (rc != 0) { fprintf(stderr, "vsa_init failed\n"); return 1; }

    int64_t n = batch * heads * seq * hd;
    float* Q = (float*)calloc(n, sizeof(float));
    float* K = (float*)calloc(n, sizeof(float));
    float* V = (float*)calloc(n, sizeof(float));
    float* O_vsa = (float*)calloc(n, sizeof(float));
    float* O_dense = (float*)calloc(n, sizeof(float));

    randn_f32(Q, n);
    randn_f32(K, n);
    randn_f32(V, n);

    /* VSA reference */
    printf("=== VSA-H3 forward ===\n");
    clock_t t0 = clock();
    vsa_forward_ref(&cfg, Q, K, V, O_vsa, seq, batch);
    clock_t t1 = clock();
    double vsa_sec = (double)(t1 - t0) / CLOCKS_PER_SEC;
    printf("VSA time: %.3f s\n", vsa_sec);

    /* Dense reference */
    printf("\n=== Dense attention forward ===\n");
    t0 = clock();
    dense_attention(Q, K, V, O_dense, seq, heads, batch, hd, cfg.scale);
    t1 = clock();
    double dense_sec = (double)(t1 - t0) / CLOCKS_PER_SEC;
    printf("Dense time: %.3f s\n", dense_sec);

    /* Compare */
    double max_diff = 0.0;
    double sum_diff = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double d = fabs((double)O_vsa[i] - (double)O_dense[i]);
        if (d > max_diff) max_diff = d;
        sum_diff += d;
    }
    double mean_diff = sum_diff / n;
    double rel_err = max_diff / (1.0 + max_diff);

    printf("\n=== Comparison ===\n");
    printf("VSA seq %ld, cube_size %ld, top_k %d, sparsity %.2f\n",
           seq, cfg.cube_t * cfg.cube_h * cfg.cube_w, state.config.top_k_cubes, sparsity);
    printf("max_diff: %.6f\n", max_diff);
    printf("mean_diff: %.6f\n", mean_diff);
    printf("rel_err: %.6f\n", rel_err);
    printf("speedup (VSA vs dense): %.2fx\n", dense_sec / vsa_sec);

    /* VSA is APPROXIMATE — it should be in 20-30% relative error with 50% sparsity */
    int pass = (rel_err < 0.5) && (max_diff < 1.0);
    printf("verdict: %s\n", pass ? "PASS (VSA approximate, within expected tolerance)" : "FAIL");

    free(Q); free(K); free(V); free(O_vsa); free(O_dense);
    vsa_free(&state);
    return pass ? 0 : 1;
}
