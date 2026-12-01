/* h3vk2_sol_rope_parity.c — gate the Sol rotary table and the in-place rotation.
 *
 * usage: h3vk2_sol_rope_parity <case_dir> <t> <h> <w> <s> <st>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "h3vk2_sol_rope.h"

static float *load(const char *dir, const char *name, size_t n) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    float *p = (float *)malloc(sizeof(float) * n);
    if (p && fread(p, sizeof(float), n, f) != n) {
        free(p);
        p = NULL;
    }
    fclose(f);
    return p;
}

static int compare(const char *label, const float *got, const float *ref, size_t n) {
    double num = 0, den = 0, dot = 0, na = 0, nb = 0, maxabs = 0;
    for (size_t i = 0; i < n; i++) {
        const double a = got[i], b = ref[i];
        const double d = a - b;
        num += d * d;
        den += b * b;
        dot += a * b;
        na += a * a;
        nb += b * b;
        if ((d < 0 ? -d : d) > maxabs) maxabs = d < 0 ? -d : d;
    }
    const double rel = den > 0 ? __builtin_sqrt(num / den) : __builtin_sqrt(num);
    const double cos = (na > 0 && nb > 0) ? dot / (__builtin_sqrt(na) * __builtin_sqrt(nb)) : 0;
    printf("  %-8s rel_L2 %.3e  cos %.9f  max_abs %.3e  (n=%zu)\n", label, rel, cos, maxabs, n);
    return rel <= 1e-6 && cos >= 0.999999 ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc != 7) {
        fprintf(stderr, "usage: %s <case_dir> <t> <h> <w> <s> <st>\n", argv[0]);
        return 2;
    }
    const char *dir = argv[1];
    const int t = atoi(argv[2]), h = atoi(argv[3]), w = atoi(argv[4]);
    const int s = atoi(argv[5]), st = atoi(argv[6]);
    const size_t n = (size_t)t * (size_t)h * (size_t)w;
    const size_t half = (size_t)n * H3_SOL_ROPE_HALF;
    const size_t xsz = n * 32 * 64;

    h3vk2_sol_rope *r = h3vk2_sol_rope_create(t, h, w, s, st);
    if (!r) {
        fprintf(stderr, "rope create failed\n");
        return 2;
    }
    float *rc = load(dir, "cos.f32", half);
    float *rs = load(dir, "sin.f32", half);
    float *xi = load(dir, "x_in.f32", xsz);
    float *xo = load(dir, "x_out.f32", xsz);
    if (!rc || !rs || !xi || !xo) {
        fprintf(stderr, "missing tensors in %s\n", dir);
        h3vk2_sol_rope_destroy(r);
        return 2;
    }
    int fail = compare("cos", r->cos, rc, half);
    fail |= compare("sin", r->sin, rs, half);

    float *x = (float *)malloc(sizeof(float) * xsz);
    memcpy(x, xi, sizeof(float) * xsz);
    for (int tok = 0; tok < (int)n; tok++)
        h3vk2_sol_rope_apply(r, tok, 32, 64, x + (size_t)tok * 32 * 64);
    fail |= compare("rotate", x, xo, xsz);

    free(x);
    free(rc);
    free(rs);
    free(xi);
    free(xo);
    h3vk2_sol_rope_destroy(r);
    printf("%s\n", fail ? "SOL ROPE PARITY FAIL" : "SOL ROPE PARITY PASS");
    return fail;
}
