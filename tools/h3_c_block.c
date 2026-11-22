/*
 * h3_c_block.c — C11 consumer of the H3 DiT-block parity harness.
 *
 * Loads the dumps produced by tools/h3_ref_block.py (synthetic block-0 weights
 * + shared inputs), runs wubumm_h3block_forward, and cosines the output against
 * the Python mlx-dit.py reference (y_py.bin). Closes the gap between "math looks
 * right" and "verified on identical bytes".
 *
 * Build:
 *   gcc -O2 -mavx2 -mfma -I src tools/h3_c_block.c src/wubumm_h3block.c \
 *       src/wubumm_matmul.c src/wubumm_rmsnorm.c src/wubumm_folded.c \
 *       -o build/h3_c_block.exe -lm
 */
#include "wubumm_h3block.h"
#include "wubumm_matmul.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define H 5376
#define HEADS 56
#define HD 128
#define INNER (HEADS * HD)
#define FFN 14336
#define SEQ 8
#define MOD 3
#define ROT_DIM 96

static int env_int(const char *name, int def) {
    const char *v = getenv(name);
    return v ? atoi(v) : def;
}

static const char *ref_dir(void) {
    const char *v = getenv("H3REF_DIR");
    return v ? v : "build/h3ref";
}

static float *load(const char *name, long n) {
    char path[512];
    snprintf(path, sizeof path, "%s/%s.bin", ref_dir(), name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERR open %s\n", path); exit(1); }
    float *buf = (float *)malloc((size_t)n * sizeof(float));
    if (fread(buf, sizeof(float), (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "ERR read %s\n", path); exit(1);
    }
    fclose(f);
    return buf;
}

static int *load_idx(const char *name, long n) {
    char path[512];
    snprintf(path, sizeof path, "%s/%s.bin", ref_dir(), name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERR open %s\n", path); exit(1); }
    int *buf = (int *)malloc((size_t)n * sizeof(int));
    if (fread(buf, sizeof(int), (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "ERR read %s\n", path); exit(1);
    }
    fclose(f);
    return buf;
}

static double cosine(const float *a, const float *b, long n) {
    double dot = 0, na = 0, nb = 0;
    for (long i = 0; i < n; i++) {
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
    }
    return dot / (sqrt(na) * sqrt(nb) + 1e-12);
}

int main(void) {
    int te_dim = env_int("H3_TE_DIM", 2688);
    float *to_q = load("to_q", (long)INNER * H);
    float *to_k = load("to_k", (long)INNER * H);
    float *to_v = load("to_v", (long)INNER * H);
    float *to_out = load("to_out", (long)H * INNER);
    float *nq = load("nq", HD);
    float *nk = load("nk", HD);
    float *ff1 = load("ff1", (long)FFN * H);
    float *ff2 = load("ff2", (long)H * FFN);
    float *ffg = load("ffg", (long)FFN * H);
    float *adaln_w = load("adaln_w", (long)6 * MOD * H * te_dim);
    float *adaln_b = load("adaln_b", (long)6 * MOD * H);
    float *norm1 = load("norm1", H);
    float *norm2 = load("norm2", H);

    float *x = load("x_in", (long)SEQ * H);
    float *temb = load("temb", te_dim);
    int   *adaln_indices = load_idx("adaln_indices", SEQ);
    float *cos = load("rotary_cos", (long)SEQ * ROT_DIM);
    float *sin = load("rotary_sin", (long)SEQ * ROT_DIM);
    float *y_py = load("y_py", (long)SEQ * H);

    wubumm_h3block_t *b = wubumm_h3block_init(
        H, HEADS, HD, FFN, te_dim,
        to_q, to_k, to_v, to_out, nq, nk,
        ff1, ff2, ffg, adaln_w, adaln_b, norm1, norm2);
    if (!b) { fprintf(stderr, "init failed\n"); return 1; }

    long scratch_n = (long)SEQ * INNER * 4 + (long)SEQ * SEQ * HEADS;
    float *scratch = (float *)malloc((size_t)scratch_n * sizeof(float));

    wubumm_h3block_forward(b, x, temb, adaln_indices, cos, sin,
                           SEQ, ROT_DIM, scratch);

    double cos_sim = cosine(x, y_py, (long)SEQ * H);
    double maxd = 0;
    for (long i = 0; i < (long)SEQ * H; i++) {
        float d = fabsf(x[i] - y_py[i]);
        if (d > maxd) maxd = d;
    }
    printf("H3 block C vs reference (%s, te_dim=%d):\n", ref_dir(), te_dim);
    printf("  cosine  = %.6f\n", cos_sim);
    printf("  maxdiff = %.6e\n", maxd);
    printf("  %s\n", cos_sim > 0.999 ? "PASS (parity)" : "FAIL");

    wubumm_h3block_close(b);
    return cos_sim > 0.999 ? 0 : 1;
}
