/* h3vk2_sol_rows_parity.c — exact-integer gate for the Sol window/global row indices.
 *
 * usage: h3vk2_sol_rows_parity <case_dir> <B> <T> <H> <W> <S> <s> <st>
 */
#include <stdio.h>
#include <stdlib.h>

#include "h3vk2_sol_rows.h"

static void *load(const char *dir, const char *name, size_t bytes) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "missing %s\n", path);
        return NULL;
    }
    void *p = malloc(bytes ? bytes : 1);
    if (p && fread(p, 1, bytes, f) != bytes) {
        free(p);
        p = NULL;
    }
    fclose(f);
    return p;
}

static int cmp_i32(const char *label, const int *got, const int *ref, size_t n) {
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < n; i++)
        if (got[i] != ref[i]) {
            if (!bad) first = i;
            bad++;
        }
    printf("  %-11s n=%-7zu mismatches=%zu", label, n, bad);
    if (bad) printf("  first at %zu: got %d want %d", first, got[first], ref[first]);
    printf("\n");
    return bad ? 1 : 0;
}

static int cmp_u8(const char *label, const unsigned char *got, const unsigned char *ref, size_t n) {
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < n; i++)
        if ((got[i] ? 1 : 0) != (ref[i] ? 1 : 0)) {
            if (!bad) first = i;
            bad++;
        }
    printf("  %-11s n=%-7zu mismatches=%zu", label, n, bad);
    if (bad) printf("  first at %zu: got %d want %d", first, got[first], ref[first]);
    printf("\n");
    return bad ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 9) {
        fprintf(stderr, "usage: %s <case_dir> <B> <T> <H> <W> <S> <s> <st>\n", argv[0]);
        return 2;
    }
    const char *dir = argv[1];
    const int B = atoi(argv[2]), T = atoi(argv[3]), H = atoi(argv[4]), W = atoi(argv[5]);
    const int S = atoi(argv[6]), s = atoi(argv[7]), st = atoi(argv[8]);

    h3vk2_sol_rows *r = h3vk2_sol_rows_create(B, T, H, W, S, s, st);
    if (!r) {
        fprintf(stderr, "rows create failed\n");
        return 2;
    }
    const size_t nq = (size_t)r->nwin * (size_t)r->L;
    const size_t nk = (size_t)r->nwin * (size_t)(r->L + 2 * S);
    const size_t bw = (size_t)5 * (size_t)H * (size_t)W;
    const size_t ng = (size_t)B * (size_t)r->nb * (bw + (size_t)S);

    int *rq = (int *)load(dir, "q_rows.i32", nq * 4);
    int *rk = (int *)load(dir, "key_rows.i32", nk * 4);
    unsigned char *rv = (unsigned char *)load(dir, "key_valid.i8", nk);
    int *ro = (int *)load(dir, "output_rows.i32", (size_t)r->N * 4);
    int *rg = (int *)load(dir, "glob_rows.i32", ng * 4);
    unsigned char *rgv = (unsigned char *)load(dir, "glob_valid.i8", ng);
    if (!rq || !rk || !rv || !ro || !rg || !rgv) {
        h3vk2_sol_rows_destroy(r);
        return 2;
    }
    int fail = 0;
    fail |= cmp_i32("q_rows", r->q_rows, rq, nq);
    fail |= cmp_i32("key_rows", r->key_rows, rk, nk);
    fail |= cmp_u8("key_valid", r->key_valid, rv, nk);
    fail |= cmp_i32("output_rows", r->output_rows, ro, (size_t)r->N);
    fail |= cmp_i32("glob_rows", r->glob_rows, rg, ng);
    fail |= cmp_u8("glob_valid", r->glob_valid, rgv, ng);

    free(rq);
    free(rk);
    free(rv);
    free(ro);
    free(rg);
    free(rgv);
    h3vk2_sol_rows_destroy(r);
    printf("%s\n", fail ? "SOL ROWS PARITY FAIL" : "SOL ROWS PARITY PASS");
    return fail;
}
