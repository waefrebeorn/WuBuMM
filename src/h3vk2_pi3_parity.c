/* h3vk2_pi3_parity.c — run the LoRA applier against a *shipped* pi-H3 adapter and compare to numpy.
 *
 * usage: h3vk2_pi3_parity <adapter.safetensors> <case_dir>
 *
 * The case dir is produced by tools/pi3_lora_ref.py from the same file. Nothing here selects the block, the rank, the
 * suffix or the expected numbers: meta.txt carries the canonical name, the key the reference read, the geometry and
 * the full-matrix aggregates. This gate only decides whether the C applier agrees.
 *
 * Two independent comparisons per case, because either alone can pass for the wrong reason:
 *   1. 64 spread output rows, elementwise (rel_L2, cos, max_abs).
 *   2. sum / sum-of-squares / max_abs over every element, in float64. A row-indexing bug or a transposed B would
 *      survive a lucky row; it does not survive these aggregates.
 * It also asserts that pi3_key() resolves the canonical name to the exact adapter key the reference used: that is the
 * alias table being checked against a real file rather than against itself.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "h3vk2_pi3.h"

typedef struct {
    char canonical[128], key[256], rows_f[256], rows_i[256];
    int out_dim, in_dim, rank;
    double sum, sumsq, max_abs;
} case_t;

static float *read_f32(const char *dir, const char *name, size_t n) {
    char p[1024]; snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "missing %s\n", p); return NULL; }
    float *b = malloc(sizeof(float) * (n ? n : 1));
    if (!b || fread(b, sizeof(float), n, f) != n) { fprintf(stderr, "short read %s\n", p); free(b); fclose(f); return NULL; }
    fclose(f); return b;
}

static int *read_i32(const char *dir, const char *name, size_t n) {
    char p[1024]; snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "missing %s\n", p); return NULL; }
    int *b = malloc(sizeof(int) * (n ? n : 1));
    if (!b || fread(b, sizeof(int), n, f) != n) { fprintf(stderr, "short read %s\n", p); free(b); fclose(f); return NULL; }
    fclose(f); return b;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <adapter.safetensors> <case_dir>\n", argv[0]); return 2; }

    char mp[1024]; snprintf(mp, sizeof mp, "%s/meta.txt", argv[2]);
    FILE *mf = fopen(mp, "r");
    if (!mf) { fprintf(stderr, "missing %s (run tools/pi3_lora_ref.py first)\n", mp); return 2; }

    long want_tensors = 0;
    case_t cases[16]; int nc = 0;
    char line[1024];
    while (fgets(line, sizeof line, mf)) {
        if (!strncmp(line, "tensors ", 8)) want_tensors = atol(line + 8);
        else if (!strncmp(line, "case ", 5) && nc < 16) {
            case_t *c = &cases[nc];
            if (sscanf(line + 5, "%127s %255s %d %d %d %255s %255s %lf %lf %lf",
                       c->canonical, c->key, &c->out_dim, &c->in_dim, &c->rank,
                       c->rows_f, c->rows_i, &c->sum, &c->sumsq, &c->max_abs) == 10) nc++;
        }
    }
    fclose(mf);
    if (!nc) { fprintf(stderr, "meta.txt carried no cases\n"); return 2; }

    wubumm_st_t *st = wubumm_st_open(argv[1]);
    if (!st) { fprintf(stderr, "cannot open adapter %s\n", argv[1]); return 2; }
    pi3_set_adapter(st, 1.0f);

    int pass = 0, fail = 0;
#define CHECK(c, ...) do { if (c) pass++; else { fail++; printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

    CHECK(pi3_adapter_tensors() == want_tensors, "adapter exposes %d tensors, reference counted %ld",
          pi3_adapter_tensors(), want_tensors);

    for (int i = 0; i < nc; i++) {
        case_t *c = &cases[i];

        char probe[256], kb[256];
        snprintf(probe, sizeof probe, "%s.lora_A.weight", c->canonical);
        const char *resolved = pi3_key(probe, kb, sizeof kb);
        CHECK(resolved && !strcmp(resolved, c->key),
              "%s resolves to %s, reference read %s", probe, resolved ? resolved : "(none)", c->key);

        size_t n = (size_t)c->out_dim * (size_t)c->in_dim;
        float *w = calloc(n, sizeof(float));
        if (!w) { CHECK(0, "%s: cannot allocate %zu floats", c->canonical, n); continue; }

        int applied = pi3_apply_lora(c->canonical, w, c->out_dim, c->in_dim, 0);  /* rank 0 = derive from adapter */
        CHECK(applied == 1, "%s: applier returned %d (want 1)", c->canonical, applied);

        if (applied == 1) {
            float *rf = read_f32(argv[2], c->rows_f, 64u * (size_t)c->in_dim);
            int *rows = read_i32(argv[2], c->rows_i, 64);
            if (rf && rows) {
                double num = 0, den = 0, dot = 0, na = 0, nb = 0, max_abs = 0;
                for (int r = 0; r < 64; r++) {
                    const float *ref = rf + (size_t)r * c->in_dim;
                    const float *got = w + (size_t)rows[r] * c->in_dim;
                    for (int j = 0; j < c->in_dim; j++) {
                        double d = (double)got[j] - (double)ref[j];
                        num += d * d; den += (double)ref[j] * (double)ref[j];
                        dot += (double)got[j] * (double)ref[j];
                        na += (double)got[j] * (double)got[j]; nb += (double)ref[j] * (double)ref[j];
                        if (fabs(d) > max_abs) max_abs = fabs(d);
                    }
                }
                double rel = den > 0 ? sqrt(num / den) : sqrt(num);
                double cos = (na > 0 && nb > 0) ? dot / (sqrt(na) * sqrt(nb)) : 1.0;
                printf("%-24s rows rel_L2 %.3e cos %.9f max_abs %.3e\n", c->canonical, rel, cos, max_abs);
                CHECK(rel < 2e-6, "%s: sampled-row rel_L2 %.3e >= 2e-6", c->canonical, rel);
                CHECK(cos > 0.999999, "%s: sampled-row cos %.9f <= 0.999999", c->canonical, cos);
                CHECK(max_abs < 1e-6, "%s: sampled-row max_abs %.3e >= 1e-6", c->canonical, max_abs);
            } else { CHECK(0, "%s: reference rows unreadable", c->canonical); }

            double sum = 0, sumsq = 0, mx = 0;
            for (size_t k = 0; k < n; k++) {
                double v = w[k];
                sum += v; sumsq += v * v;
                if (fabs(v) > mx) mx = fabs(v);
            }
            double esum = fabs(sum - c->sum) / (fabs(c->sum) > 1e-12 ? fabs(c->sum) : 1.0);
            double esq = fabs(sumsq - c->sumsq) / (c->sumsq > 1e-12 ? c->sumsq : 1.0);
            double emx = fabs(mx - c->max_abs) / (c->max_abs > 1e-12 ? c->max_abs : 1.0);
            printf("%-24s full  sum rel %.3e  sumsq rel %.3e  max_abs rel %.3e\n", c->canonical, esum, esq, emx);
            CHECK(esq < 1e-9, "%s: full-matrix sum-of-squares differs by %.3e", c->canonical, esq);
            CHECK(emx < 1e-6, "%s: full-matrix max_abs differs by %.3e", c->canonical, emx);
            CHECK(esum < 1e-6, "%s: full-matrix sum differs by %.3e", c->canonical, esum);
            free(rf); free(rows);
        }
        free(w);
    }

    pi3_set_adapter(NULL, 0.0f);
    wubumm_st_close(st);
    printf("%d checks, %d failed\n", pass, fail);
    return fail ? 1 : 0;
}
