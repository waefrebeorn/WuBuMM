/*
 * c_kokoro_voice_st.c — gate for the Kokoro style-table reader.
 *
 * Proves three things with real bytes, not "looks right":
 *   1. the C reader returns the SAME bytes torch wrote for row N
 *      (tools/kokoro_voice_dump.py --row N).
 *   2. the row pointer carries the right stride: row N+1 - row N == dim floats.
 *   3. bounds: 0 and rows are refused, 1 .. rows-1 are served.
 *
 * usage: c_kokoro_voice_st <voice.bin> <rows> <dim> <ntok> <refrow.bin> [<refrow2.bin>]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/wubumm_kokoro_voice.h"

static int read_file(const char *path, unsigned char **buf, long *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 0; }
    *n = ftell(f);
    if (*n < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return 0; }
    *buf = (unsigned char *)malloc((size_t)*n);
    if (!*buf) { fclose(f); return 0; }
    size_t got = fread(*buf, 1, (size_t)*n, f);
    fclose(f);
    return got == (size_t)*n;
}

int main(int argc, char **argv)
{
    if (argc < 6) {
        fprintf(stderr,
                "usage: %s <voice.bin> <rows> <dim> <ntok> <refrow.bin> [<refrow2.bin>]\n",
                argv[0]);
        return 2;
    }
    const char *bin = argv[1];
    int rows = atoi(argv[2]);
    int dim = atoi(argv[3]);
    int ntok = atoi(argv[4]);

    wubumm_kokoro_voice_t *v = wubumm_kokoro_voice_open(bin, rows, dim);
    if (!v) { fprintf(stderr, "open failed: %s (%dx%d)\n", bin, rows, dim); return 1; }
    printf("opened %s rows=%d dim=%d\n", bin,
           wubumm_kokoro_voice_rows(v), wubumm_kokoro_voice_dim(v));

    int fails = 0;

    const float *row = wubumm_kokoro_voice_row(v, ntok);
    if (!row) { fprintf(stderr, "row %d refused\n", ntok); return 1; }

    unsigned char *ref = NULL;
    long refn = 0;
    if (!read_file(argv[5], &ref, &refn)) { fprintf(stderr, "cannot read %s\n", argv[5]); return 1; }
    if (refn != (long)dim * (long)sizeof(float)) {
        fprintf(stderr, "ref row is %ld B, expected %d floats\n", refn, dim);
        return 1;
    }
    int exact = (memcmp(row, ref, (size_t)refn) == 0);
    double max_abs = 0.0;
    {
        const float *a = row;
        const float *b = (const float *)ref;
        for (int i = 0; i < dim; i++) {
            double d = (double)a[i] - (double)b[i];
            if (d < 0) d = -d;
            if (d > max_abs) max_abs = d;
        }
    }
    printf("row %d vs torch dump: bytes_equal=%s max_abs=%.9g\n",
           ntok, exact ? "YES" : "NO", max_abs);
    if (!exact) fails++;

    /* stride check against a second exported row, if given */
    if (argc > 6) {
        int ntok2 = ntok + 1;
        const float *row2 = wubumm_kokoro_voice_row(v, ntok2);
        unsigned char *ref2 = NULL; long ref2n = 0;
        if (!row2) { fprintf(stderr, "row %d refused\n", ntok2); fails++; }
        else if (read_file(argv[6], &ref2, &ref2n) && ref2n == (long)dim * (long)sizeof(float)) {
            int ok2 = (memcmp(row2, ref2, (size_t)ref2n) == 0);
            long ptr_delta = (const char *)row2 - (const char *)row;
            printf("row %d vs torch dump: bytes_equal=%s  ptr_delta=%ld B (expect %ld)\n",
                   ntok2, ok2 ? "YES" : "NO", ptr_delta, (long)dim * (long)sizeof(float));
            if (!ok2 || ptr_delta != (long)dim * (long)sizeof(float)) fails++;
        } else { fprintf(stderr, "cannot read %s\n", argv[6]); fails++; }
        free(ref2);
    }

    /* bounds */
    struct { int n; int want_null; } cases[] = { {0, 1}, {-3, 1}, {rows, 1}, {rows + 50, 1},
                                                 {1, 0}, {rows - 1, 0} };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        const float *p = wubumm_kokoro_voice_row(v, cases[i].n);
        int good = cases[i].want_null ? (p == NULL) : (p != NULL);
        printf("bounds n=%d -> %s (%s)\n", cases[i].n, p ? "row" : "NULL",
               good ? "ok" : "FAIL");
        if (!good) fails++;
    }

    printf("row_calls=%lu\n", wubumm_kokoro_voice_row_calls());
    wubumm_kokoro_voice_close(v);
    free(ref);

    if (fails) { printf("GATE FAIL (%d)\n", fails); return 1; }
    printf("GATE PASS\n");
    return 0;
}
