/* test_h3_rope_tables — the engine-facing table builder (src/wubumm_h3_rope_tables.c).
 *
 * Proves the three modes the engine relies on: silent fallback when a take has no packed layout,
 * hard refusal when a run requires one, and tables that are bit-identical to the module's own
 * output when the layout is present. Also covers the two inconsistencies (row count, inv_freq
 * count) that would otherwise produce a silently wrong basis.
 *
 * usage: test_h3_rope_tables.exe    (exit 0 == all pass)
 */
#include "../src/wubumm_h3_rope.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#define MKDIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#define MKDIR(p) mkdir(p, 0777)
#endif

static int failures = 0;

static void check(int cond, const char *what)
{
    printf("%s  %s\n", cond ? "PASS" : "FAIL", what);
    if (!cond) failures++;
}

#define TOKENS 4
#define WIDTH96 (TOKENS * 96)

static int write_positions(const char *dir)
{
    char p[512];
    snprintf(p, sizeof(p), "%s/positions.txt", dir);
    FILE *f = fopen(p, "w");
    if (!f) return -1;
    fprintf(f, "# packed layout: text rows then media rows\n0 0 0\n1.6666666666666667 0 0\n0 0 -1\n55 1 2\n");
    fclose(f);
    return 0;
}

static int write_inv(const char *dir, int n)
{
    char p[512];
    snprintf(p, sizeof(p), "%s/rope_inv_freq.f32", dir);
    float inv[64];
    wubumm_h3_rope_default_inv_freq(inv, n);
    FILE *f = fopen(p, "wb");
    if (!f) return -1;
    size_t w = fwrite(inv, sizeof(float), (size_t)n, f);
    fclose(f);
    return w == (size_t)n ? 0 : -1;
}

static void remove_file(const char *dir, const char *name)
{
    char p[512];
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    remove(p);
}

int main(void)
{
    const char *dir = "build/_test_take";
    MKDIR(dir);
    char stale[512];
    snprintf(stale, sizeof(stale), "%s/positions.txt", dir);
    remove(stale);
    snprintf(stale, sizeof(stale), "%s/rope_inv_freq.f32", dir);
    remove(stale);

    float *cos_t = (float *)malloc(WIDTH96 * sizeof(float));
    float *sin_t = (float *)malloc(WIDTH96 * sizeof(float));
    if (!cos_t || !sin_t) {
        printf("FAIL  allocation\n");
        return 2;
    }
    memset(cos_t, 0x5A, WIDTH96 * sizeof(float));
    memset(sin_t, 0x5A, WIDTH96 * sizeof(float));

    /* 1. no layout -> silent fallback, caller keeps its own tables */
    check(wubumm_h3_rope_tables_from_dir(dir, TOKENS, cos_t, sin_t, 0) == 0,
          "missing layout: returns 0 (caller keeps legacy tables)");
    check(((unsigned char *)cos_t)[0] == 0x5A, "missing layout: does not touch the output buffer");

    /* 2. no layout + require -> hard refusal */
    check(wubumm_h3_rope_tables_from_dir(dir, TOKENS, cos_t, sin_t, 1) == -1,
          "missing layout + require: returns -1");

    /* 3. layout present -> tables bit-identical to the module's own output */
    check(write_positions(dir) == 0, "setup: positions.txt");
    check(write_inv(dir, 16) == 0, "setup: rope_inv_freq.f32");
    memset(cos_t, 0, WIDTH96 * sizeof(float));
    memset(sin_t, 0, WIDTH96 * sizeof(float));
    check(wubumm_h3_rope_tables_from_dir(dir, TOKENS, cos_t, sin_t, 0) == 1,
          "layout present: returns 1 (packed basis used)");

    double pos[TOKENS * 3] = {0.0, 0.0, 0.0, 1.6666666666666667, 0.0, 0.0, 0.0, 0.0, -1.0, 55.0, 1.0, 2.0};
    float inv[16];
    wubumm_h3_rope_default_inv_freq(inv, 16);
    float *want_c = (float *)malloc(WIDTH96 * sizeof(float));
    float *want_s = (float *)malloc(WIDTH96 * sizeof(float));
    float *half_c = (float *)malloc((size_t)TOKENS * 48 * sizeof(float));
    float *half_s = (float *)malloc((size_t)TOKENS * 48 * sizeof(float));
    wubumm_h3_rope_freqs(pos, TOKENS, inv, 16, half_c, half_s);
    wubumm_h3_rope_duplicate(half_c, TOKENS, 48, want_c);
    wubumm_h3_rope_duplicate(half_s, TOKENS, 48, want_s);
    check(memcmp(cos_t, want_c, WIDTH96 * sizeof(float)) == 0, "layout present: cos tables bit-identical");
    check(memcmp(sin_t, want_s, WIDTH96 * sizeof(float)) == 0, "layout present: sin tables bit-identical");

    /* 4. row count mismatch */
    check(wubumm_h3_rope_tables_from_dir(dir, TOKENS + 1, cos_t, sin_t, 1) == -1,
          "row count mismatch + require: returns -1");
    check(wubumm_h3_rope_tables_from_dir(dir, TOKENS + 1, cos_t, sin_t, 0) == 0,
          "row count mismatch without require: falls back");

    /* 5. inv_freq with the wrong count cannot fill a 96-wide table */
    check(write_inv(dir, 8) == 0, "setup: 8-value inv_freq");
    check(wubumm_h3_rope_tables_from_dir(dir, TOKENS, cos_t, sin_t, 1) == -1,
          "8 freqs + require: returns -1 (would not fill 96)");

    /* 6. missing inv_freq falls back to the 10000^(-i/16) law, still a packed basis */
    remove_file(dir, "rope_inv_freq.f32");
    check(wubumm_h3_rope_tables_from_dir(dir, TOKENS, cos_t, sin_t, 1) == 1,
          "missing inv_freq: packed basis with the default law");

    remove_file(dir, "positions.txt");
    free(cos_t);
    free(sin_t);
    free(want_c);
    free(want_s);
    free(half_c);
    free(half_s);
    printf("\n%s (%d failure(s))\n", failures ? "ROPE TABLES: FAIL" : "ROPE TABLES: PASS", failures);
    return failures ? 1 : 0;
}
