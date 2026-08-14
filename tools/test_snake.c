/*
 * tools/test_snake.c — test Snake activation and vocoder kernels.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "wubumm_snake.h"
#include "wubumm_folded.h"

static int fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("  FAIL: %s\n", msg); fail++; } } while(0)

static void test_snake_basic(void) {
    printf("-- Snake activation basic --\n");
    int n = 16, channels = 4;
    float *x = (float*)malloc((size_t)channels * n * sizeof(float));
    float *out = (float*)malloc((size_t)channels * n * sizeof(float));
    float *alpha = (float*)malloc((size_t)channels * sizeof(float));
    float *ref = (float*)malloc((size_t)channels * n * sizeof(float));

    for (int c = 0; c < channels; c++) {
        alpha[c] = 0.5f + (float)c * 0.1f;
        for (int i = 0; i < n; i++) {
            x[c * n + i] = (float)(i - n/2) * 0.1f;
        }
    }

    /* Compute reference: x + sin(ax)^2 / a */
    for (int c = 0; c < channels; c++) {
        float a = alpha[c];
        float inv_a = 1.0f / a;
        for (int i = 0; i < n; i++) {
            float val = a * x[c * n + i];
            float s = sinf(val);
            ref[c * n + i] = x[c * n + i] + inv_a * s * s;
        }
    }

    /* Our implementation */
    wubumm_snake(x, out, alpha, n, channels);

    float max_diff = 0;
    for (int i = 0; i < channels * n; i++) {
        float diff = fabsf(out[i] - ref[i]);
        if (diff > max_diff) max_diff = diff;
    }
    printf("  max diff vs reference: %.6e\n", max_diff);
    CHECK(max_diff < 1e-4f, "Snake activation matches reference");
    free(x); free(out); free(alpha); free(ref);
}

static void test_snake_inplace(void) {
    printf("-- Snake in-place (out == x) --\n");
    int n = 32, channels = 8;
    float *x = (float*)malloc((size_t)channels * n * sizeof(float));
    float *alpha = (float*)malloc((size_t)channels * sizeof(float));

    for (int c = 0; c < channels; c++) {
        alpha[c] = 0.5f;
        for (int i = 0; i < n; i++)
            x[c * n + i] = (float)(i % 8) * 0.05f;
    }

    /* In-place operation should work */
    wubumm_snake(x, x, alpha, n, channels);

    int finite = 1;
    for (int i = 0; i < channels * n; i++)
        if (!isfinite(x[i])) { finite = 0; break; }
    CHECK(finite, "Snake in-place produces finite values");
    free(x); free(alpha);
}

static void test_snake_continuity(void) {
    printf("-- Snake continuity (small input ≈ identity) --\n");
    /* For very small x: sin(ax) ≈ ax, so sin(ax)^2/a ≈ a*x^2 → 0 */
    /* Snake(x) ≈ x for small x */
    int n = 8, channels = 1;
    float x[8], out[8], alpha[1] = {1.0f};
    float ref[8];

    for (int i = 0; i < n; i++) {
        x[i] = (float)i * 0.001f;  /* very small */
        ref[i] = x[i];  /* approximately identity */
    }

    wubumm_snake(x, out, alpha, n, channels);

    float max_diff = 0;
    for (int i = 0; i < n; i++) {
        float diff = fabsf(out[i] - ref[i]);
        if (diff > max_diff) max_diff = diff;
    }
    printf("  max deviation from identity (small x): %.6e\n", max_diff);
    CHECK(max_diff < 0.01f, "Snake ≈ identity for small inputs");
}

int main(void) {
    srand(42);
    printf("=== WuBuMM Snake/vocoder tests ===\n");
    test_snake_basic();
    test_snake_inplace();
    test_snake_continuity();
    printf("\n=== %s ===\n", fail ? "SOME FAILED" : "ALL PASSED");
    return fail ? 1 : 0;
}
