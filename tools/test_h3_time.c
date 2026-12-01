/* test_h3_time — pin src/wubumm_h3_time.c to goldens produced by torch itself.
 *
 *   ./build/test_h3_time.exe [golden.txt] [table.f32]
 *
 * Golden lines (see tools/gen_h3_time_golden.py):
 *   SIGMAS <points> <shift> <n> <v...>
 *   TEMBED <t> <k> <v...>
 *   EULER  <sigma_curr> <sigma_next> <n> <state...> <denoised...> <expected...>
 *
 * The check reports the count of bit-identical results as well as the max error, because "matches to
 * 1e-7" and "matches bit-for-bit" are different claims and only the second one is parity.
 */
#include "wubumm_h3_time.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
static int checks = 0;
static int bit_exact = 0;
static int compared = 0;

#define CHECK(cond, ...) do {                                   \
    checks++;                                                   \
    if (!(cond)) { failures++; printf("FAIL "); printf(__VA_ARGS__); printf("\n"); } \
} while (0)

static char *slurp(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    buf[n] = 0;
    fclose(f);
    return buf;
}

static float *load_f32(const char *path, size_t *n_out)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    float *buf = malloc((size_t)bytes);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)bytes, f) != (size_t)bytes) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *n_out = (size_t)bytes / sizeof(float);
    return buf;
}

static unsigned bits(float v) { unsigned u; memcpy(&u, &v, 4); return u; }

/* Advance *pp past `fields` whitespace-separated tokens (parsed as float, which is exact for the
 * integer fields these goldens carry). */
static void skip_fields(char **pp, int fields)
{
    char *q = *pp;
    for (int i = 0; i < fields; i++) { (void)strtof(q, &q); }
    while (*q == ' ') q++;
    *pp = q;
}

static void cmp(const char *tag, float got, float want)
{
    compared++;
    if (bits(got) == bits(want)) bit_exact++;
    if (fabsf(got - want) > 1e-6f * (1.0f + fabsf(want)))
        printf("FAIL %s: got %.9g want %.9g\n", tag, got, want), failures++;
}

int main(int argc, char **argv)
{
    const char *golden = argc > 1 ? argv[1] : "build/_h3_time_golden.txt";
    const char *table_path = argc > 2 ? argv[2] : "build/_adaln_t_table.f32";

    char *text = slurp(golden);
    if (!text) { printf("SKIP no golden at %s\n", golden); return 0; }
    size_t tn = 0;
    float *table = load_f32(table_path, &tn);
    if (!table) { printf("SKIP no table at %s\n", table_path); free(text); return 0; }
    const int grid = 1025, k = 8;
    CHECK(tn == (size_t)grid * (size_t)k, "table has %zu floats, expected %d", tn, grid * k);

    char *line = strtok(text, "\n");
    int cases = 0;
    while (line) {
        if (!strncmp(line, "SIGMAS ", 7)) {
            int points = 0, n = 0;
            float shift = 0.0f;
            char *p = line + 7;
            if (sscanf(p, "%d %f %d", &points, &shift, &n) == 3) {
                float got[WUBUMM_H3_MAX_SIGMAS];
                int gn = wubumm_h3_sigmas_shifted(points, shift, got, WUBUMM_H3_MAX_SIGMAS);
                CHECK(gn == n, "SIGMAS(%d, %.3f): count %d want %d", points, shift, gn, n);
                skip_fields(&p, 3);
                for (int i = 0; i < n && i < gn; i++) {
                    float want = strtof(p, &p);
                    char tag[64];
                    snprintf(tag, sizeof tag, "sigma(%d,%.3g)[%d]", points, shift, i);
                    cmp(tag, got[i], want);
                }
                cases++;
            } else failures++;
        } else if (!strncmp(line, "TEMBED ", 7)) {
            float t = 0.0f;
            int kk = 0;
            char *p = line + 7;
            if (sscanf(p, "%f %d", &t, &kk) == 2 && kk == k) {
                float got[64];
                wubumm_h3_t_embed(table, grid, k, t, got);
                skip_fields(&p, 2);
                for (int j = 0; j < kk; j++) {
                    float want = strtof(p, &p);
                    char tag[64];
                    snprintf(tag, sizeof tag, "tembed(%.4g)[%d]", t, j);
                    cmp(tag, got[j], want);
                }
                cases++;
            } else failures++;
        } else if (!strncmp(line, "EULER ", 6)) {
            float sc = 0.0f, sn = 0.0f;
            int n = 0;
            char *p = line + 6;
            if (sscanf(p, "%f %f %d", &sc, &sn, &n) == 3 && n > 0 && n <= 64) {
                skip_fields(&p, 3);
                float state[64], denoised[64], want[64];
                for (int i = 0; i < n; i++) state[i] = strtof(p, &p);
                for (int i = 0; i < n; i++) denoised[i] = strtof(p, &p);
                for (int i = 0; i < n; i++) want[i] = strtof(p, &p);
                if (wubumm_h3_euler_step(state, denoised, sc, sn, (size_t)n) != 0) failures++;
                for (int i = 0; i < n; i++) {
                    char tag[64];
                    snprintf(tag, sizeof tag, "euler(%.3g->%.3g)[%d]", sc, sn, i);
                    cmp(tag, state[i], want[i]);
                }
                cases++;
            } else failures++;
        }
        line = strtok(NULL, "\n");
    }

    CHECK(cases >= 15, "parsed %d golden cases (expected 15)", cases);
    printf("bit-exact %d/%d, max tolerance 1e-6 relative\n", bit_exact, compared);
    printf("H3 TIME: %s (%d checks, %d failure(s))\n", failures ? "FAIL" : "PASS", checks, failures);
    free(table);
    free(text);
    return failures ? 1 : 0;
}
