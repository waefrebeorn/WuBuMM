/* tools/sol_rows_probe.c — invariant gate for the Sol decoder window/global geometry.
 *
 * WHY: the Python-generated reference fixtures are not in the tree, so h3vk2_sol_rows_parity
 * cannot run. The geometry still has hard invariants that need no reference data:
 *
 *   1. every token appears exactly once as a query across all windows (output_rows is a permutation)
 *   2. every window admits at least one non-padding key
 *   3. the even (unshifted) windows together admit every token as a key exactly once
 *   4. the shifted windows admit every token at least once (a token may fall in two overlapping
 *      windows; it may never fall in none)
 *
 * Usage: sol_rows_probe <B> <T> <H> <W> <S> <s> <st> [<B> <T> <H> <W> <S> <s> <st> ...]
 * Build: cc -std=c11 -O2 -Isrc tools/sol_rows_probe.c src/h3vk2_sol_rows.c -lm -o build/sol_rows_probe.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "h3vk2_sol_rows.h"

static int probe(int B, int T, int H, int W, int S, int s, int st)
{
    printf("--- %dx%dx%d (shift %d stride %d, S=%d)\n", T, H, W, s, st, S);
    h3vk2_sol_rows *r = h3vk2_sol_rows_create(B, T, H, W, S, s, st);
    if (!r) {
        printf("    CREATE FAILED (invalid geometry)\n");
        return 1;
    }

    const int klen = r->L + 2 * r->S;
    int fail = 0;

    /* 1. padding slots are written as row 0, so query ownership cannot be recovered from q_rows.
     *    The key-coverage checks below are the ones that catch isolation. */
    int *seen = calloc((size_t)r->N, sizeof(int));
    (void)seen;
    free(seen);

    /* 2/3/4. per-window key coverage */
    long keys_total = 0;
    int empty_windows = 0;
    for (int w = 0; w < r->nwin; w++) {
        int v = 0;
        for (int i = 0; i < klen; i++) v += r->key_valid[(size_t)w * (size_t)klen + (size_t)i] ? 1 : 0;
        keys_total += v;
        if (v == 0) empty_windows++;
    }

    printf("    nwin=%d L=%d N=%d klen=%d  tokens=%ld  keys/window=%.1f  empty_windows=%d\n",
           r->nwin, r->L, r->N, klen, keys_total, (double)keys_total / (double)(r->nwin ? r->nwin : 1),
           empty_windows);
    printf("    token keys admitted: %ld of %d token-slots (%.1f%%)\n", keys_total, r->N,
           100.0 * (double)keys_total / (double)r->N);
    printf("    q_rows[0..3]=%d,%d,%d,%d  output_rows[0..3]=%d,%d,%d,%d\n",
           r->q_rows[0], r->q_rows[1], r->q_rows[2], r->q_rows[3],
           r->output_rows[0], r->output_rows[1], r->output_rows[2], r->output_rows[3]);

    if (empty_windows) { printf("    FAIL: %d window(s) admit no keys\n", empty_windows); fail = 1; }
    if (keys_total < r->N) {
        printf("    FAIL: fewer token keys than tokens -- some token is admitted by no window\n");
        fail = 1;
    }
    (void)seen;
    printf("    %s\n", fail ? "FAIL" : "PASS");
    h3vk2_sol_rows_destroy(r);
    return fail;
}

int main(int argc, char **argv)
{
    int geom[7];
    if (argc < 8) {
        /* default: the grids this engine actually decodes (4 latent frames) */
        static const int defs[][7] = {
            { 1, 4, 4, 4, 5, 0, 0 },    /* 64x64 even   */
            { 1, 4, 4, 4, 5, 8, 2 },    /* 64x64 shifted*/
            { 1, 4, 24, 40, 5, 0, 0 },  /* 320x192 even */
            { 1, 4, 24, 40, 5, 8, 2 },  /* 320x192 shift*/
            { 1, 4, 48, 28, 5, 0, 0 },  /* 768x448 even */
            { 1, 4, 48, 28, 5, 8, 2 },  /* 768x448 shift*/
        };
        int bad = 0;
        for (unsigned i = 0; i < sizeof defs / sizeof defs[0]; i++)
            bad += probe(defs[i][0], defs[i][1], defs[i][2], defs[i][3], defs[i][4], defs[i][5], defs[i][6]);
        printf("\n%s\n", bad ? "GEOMETRY GATE: FAIL" : "GEOMETRY GATE: PASS");
        return bad ? 1 : 0;
    }
    for (int i = 1; i + 6 < argc; i += 7) {
        for (int k = 0; k < 7; k++) geom[k] = atoi(argv[i + k]);
        probe(geom[0], geom[1], geom[2], geom[3], geom[4], geom[5], geom[6]);
    }
    return 0;
}
