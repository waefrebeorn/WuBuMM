/* h3vk2_sol_block_parity.c — gate one Sol decoder layer against the reference.
 *
 * usage: h3vk2_sol_block_parity <case_dir> <B> <T> <H> <W> <S> <s> <st> <dim> <heads> <dh> <ffn>
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "h3vk2_sol_block.h"

static float *ld(const char *dir, const char *name, size_t n) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.f32", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "missing %s\n", path);
        return NULL;
    }
    float *p = (float *)malloc(sizeof(float) * n);
    if (p && fread(p, sizeof(float), n, f) != n) {
        free(p);
        p = NULL;
        fprintf(stderr, "short read %s\n", path);
    }
    fclose(f);
    return p;
}

static int cmp(const char *label, const float *got, const float *ref, size_t n, double tol) {
    double num = 0, den = 0, dot = 0, na = 0, nb2 = 0, mx = 0;
    for (size_t i = 0; i < n; i++) {
        const double a = got[i], b = ref[i], d = a - b;
        num += d * d;
        den += b * b;
        dot += a * b;
        na += a * a;
        nb2 += b * b;
        if (fabs(d) > mx) mx = fabs(d);
    }
    const double rel = den > 0 ? sqrt(num / den) : sqrt(num);
    const double c = (na > 0 && nb2 > 0) ? dot / (sqrt(na) * sqrt(nb2)) : 0;
    const int ok = rel <= tol && c >= 0.999999;
    printf("  %-9s rel_L2 %.3e  cos %.9f  max_abs %.3e  n=%-7zu %s\n", label, rel, c, mx, n,
           ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc != 13) {
        fprintf(stderr,
                "usage: %s <dir> <B> <T> <H> <W> <S> <s> <st> <dim> <heads> <dh> <ffn>\n", argv[0]);
        return 2;
    }
    const char *dir = argv[1];
    const int B = atoi(argv[2]), T = atoi(argv[3]), H = atoi(argv[4]), W = atoi(argv[5]);
    const int S = atoi(argv[6]), s = atoi(argv[7]), st = atoi(argv[8]);
    h3vk2_sol_cfg cfg = {atoi(argv[9]), atoi(argv[10]), atoi(argv[11]), atoi(argv[12]), 1e-5f};
    const int nb = (T + 4) / 5;
    const int N = B * T * H * W, Ng = B * nb * S, NR = N + Ng;
    const size_t d = (size_t)cfg.dim;

    h3vk2_sol_w w = {0};
    w.norm1 = ld(dir, "norm1", d);
    w.norm2 = ld(dir, "norm2", d);
    w.scale1 = ld(dir, "scale1", d);
    w.scale2 = ld(dir, "scale2", d);
    w.qkv_w = ld(dir, "qkv_w", 3 * d * d);
    w.qkv_b = ld(dir, "qkv_b", 3 * d);
    w.out_w = ld(dir, "out_w", d * d);
    w.out_b = ld(dir, "out_b", d);
    w.w1 = ld(dir, "w1", (size_t)2 * (size_t)cfg.ffn * d);
    w.w1_b = ld(dir, "w1_b", (size_t)2 * (size_t)cfg.ffn);
    w.w2 = ld(dir, "w2", d * (size_t)cfg.ffn);
    w.w2_b = ld(dir, "w2_b", d);
    float *x = ld(dir, "x", (size_t)N * d);
    float *g = ld(dir, "g", (size_t)Ng * d);
    if (!w.norm1 || !w.norm2 || !w.scale1 || !w.scale2 || !w.qkv_w || !w.qkv_b || !w.out_w || !w.out_b ||
        !w.w1 || !w.w1_b || !w.w2 || !w.w2_b || !x || !g) {
        fprintf(stderr, "weight/input load failed\n");
        return 2;
    }

    h3vk2_sol_rope *rope = h3vk2_sol_rope_create(T, H, W, s, st);
    h3vk2_sol_rows *rows = h3vk2_sol_rows_create(B, T, H, W, S, s, st);
    if (!rope || !rows) {
        fprintf(stderr, "geometry create failed\n");
        return 2;
    }

    float *yx = (float *)calloc((size_t)N * d, sizeof(float));
    float *yg = (float *)calloc((size_t)Ng * d, sizeof(float));
    h3vk2_sol_trace tr = {0};
    tr.n1 = (float *)calloc((size_t)NR * d, sizeof(float));
    tr.qkv = (float *)calloc((size_t)NR * 3 * d, sizeof(float));
    tr.q = (float *)calloc((size_t)N * cfg.heads * cfg.dh, sizeof(float));
    tr.o = (float *)calloc((size_t)N * d, sizeof(float));
    tr.og = (float *)calloc((size_t)Ng * d, sizeof(float));
    tr.x_attn = (float *)calloc((size_t)N * d, sizeof(float));
    if (h3vk2_sol_block_forward(&cfg, &w, x, g, rope, rows, yx, yg, &tr) != 0) {
        fprintf(stderr, "block forward failed\n");
        return 2;
    }

    int fail = 0;
    const double tol = 2e-6;
    struct { const char *name; const float *got; size_t n; } stages[] = {
        {"n1", tr.n1, (size_t)NR * d},
        {"qkv", tr.qkv, (size_t)NR * 3 * d},
        {"q_rope", tr.q, (size_t)N * cfg.heads * cfg.dh},
        {"o", tr.o, (size_t)N * d},
        {"og", tr.og, (size_t)Ng * d},
        {"x_attn", tr.x_attn, (size_t)N * d},
        {"y", yx, (size_t)N * d},
        {"yg", yg, (size_t)Ng * d},
    };
    for (size_t i = 0; i < sizeof stages / sizeof stages[0]; i++) {
        float *ref = ld(dir, stages[i].name, stages[i].n);
        if (!ref) {
            fail = 1;
            continue;
        }
        fail |= cmp(stages[i].name, stages[i].got, ref, stages[i].n, tol);
        free(ref);
    }
    printf("%s\n", fail ? "SOL BLOCK PARITY FAIL" : "SOL BLOCK PARITY PASS");

    h3vk2_sol_rope_destroy(rope);
    h3vk2_sol_rows_destroy(rows);
    return fail;
}
