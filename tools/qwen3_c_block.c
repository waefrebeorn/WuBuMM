/* qwen3_c_block.c — C11 consumer for the Qwen3 block parity harness.
 * Reads dumps from build/qwen3ref/, runs wubumm_qwen3_forward for 2 positions,
 * and cosine-compares against the Python reference (y0/y1). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_qwen3.h"

#define H 16
#define QH 4
#define KVH 2
#define HD 8
#define FF 32
#define MAXCTX 8
#define BASE 10000.0f

static float *load(const char *name, long n) {
    char p[512]; snprintf(p, sizeof p, "build/qwen3ref/%s", name);
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "LOAD FAIL %s\n", p); exit(2); }
    float *b = (float*)malloc(n * sizeof(float));
    if (fread(b, sizeof(float), n, f) != (size_t)n) { fprintf(stderr, "READ FAIL %s\n", p); exit(2); }
    fclose(f);
    return b;
}

static float cosine(const float *a, const float *b, long n) {
    double d=0, na=0, nb=0;
    for (long i=0;i<n;i++){ d+=(double)a[i]*b[i]; na+=(double)a[i]*a[i]; nb+=(double)b[i]*b[i]; }
    return (float)(d / (sqrt(na)*sqrt(nb) + 1e-12));
}

int main(void) {
    float *wq = load("wq", (long)QH*HD*H);
    float *wk = load("wk", (long)KVH*HD*H);
    float *wv = load("wv", (long)KVH*HD*H);
    float *wo = load("wo", (long)H*QH*HD);
    float *w1 = load("w1", (long)FF*H);
    float *w3 = load("w3", (long)FF*H);
    float *w2 = load("w2", (long)H*FF);
    float *n1 = load("n1", H);
    float *n2 = load("n2", H);
    float *qn = load("qn", (long)QH*HD);
    float *kn = load("kn", (long)KVH*HD);
    float *x0 = load("x0", H);
    float *x1 = load("x1", H);
    float *y0 = load("y0", H);
    float *y1 = load("y1", H);

    float *kc = (float*)calloc((size_t)KVH*MAXCTX*HD, sizeof(float));
    float *vc = (float*)calloc((size_t)KVH*MAXCTX*HD, sizeof(float));

    wubumm_qwen3_t *b = wubumm_qwen3_init_ex(
        H, QH, KVH, HD, FF, MAXCTX,
        wq, wk, wv, wo, w1, w3, w2, n1, n2, qn, kn, BASE, kc, vc);
    if (!b) { fprintf(stderr, "init FAIL\n"); return 1; }

    wubumm_qwen3_forward(b, x0, 0);
    float cos0 = cosine(x0, y0, H);
    float max0 = 0; for (int i=0;i<H;i++){ float e=fabsf(x0[i]-y0[i]); if (e>max0) max0=e; }

    wubumm_qwen3_forward(b, x1, 1);
    float cos1 = cosine(x1, y1, H);
    float max1 = 0; for (int i=0;i<H;i++){ float e=fabsf(x1[i]-y1[i]); if (e>max1) max1=e; }

    wubumm_qwen3_close(b);
    free(kc); free(vc);
    free(wq); free(wk); free(wv); free(wo); free(w1); free(w3); free(w2);
    free(n1); free(n2); free(qn); free(kn); free(x0); free(x1); free(y0); free(y1);

    printf("  Qwen3 pos0: cosine=%.6f maxdiff=%.6e\n", cos0, max0);
    printf("  Qwen3 pos1: cosine=%.6f maxdiff=%.6e\n", cos1, max1);
    int pass = (cos0 > 0.999f) && (cos1 > 0.999f) && (max0 < 1e-3f) && (max1 < 1e-3f);
    printf("  %s\n", pass ? "PASS (parity)" : "FAIL");
    return pass ? 0 : 1;
}
