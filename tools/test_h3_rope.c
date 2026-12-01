/* test_h3_rope — unit tests for the packed-layout rotary tables.
 *
 * Covers the parts the fixture check cannot: the position/inv_freq loaders, the angle law on
 * values the layout actually produces (fractional pixel-frame clock), and the duplicated table.
 *
 * usage: test_h3_rope.exe    (exit 0 == all pass)
 */
#include "../src/wubumm_h3_rope.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

static void check(int cond, const char *what)
{
    printf("%s  %s\n", cond ? "PASS" : "FAIL", what);
    if (!cond) failures++;
}

int main(void)
{
    /* 1. positions loader, including the fractional clock and a comment line */
    const char *path = "build/_test_positions.txt";
    FILE *f = fopen(path, "w");
    if (!f) {
        printf("FAIL  cannot write %s\n", path);
        return 2;
    }
    fprintf(f, "# packed layout positions\n0 0 0\n512 0 0\n603.6666666666666 0 -5.466252583997981\n");
    fclose(f);

    double *pos = NULL;
    int seq = 0;
    check(wubumm_h3_rope_load_positions(path, &pos, &seq) == 0, "positions: load 3 rows");
    check(seq == 3, "positions: seq == 3");
    check(pos && pos[3] == 512.0, "positions: row 1 t == 512");
    check(pos && pos[6] == 603.6666666666666, "positions: row 2 t keeps the fractional clock");
    check(pos && pos[8] == -5.466252583997981, "positions: row 2 w");

    /* 2. inv_freq: the law used only when the checkpoint buffer is absent */
    float inv[16];
    wubumm_h3_rope_default_inv_freq(inv, 16);
    check(inv[0] == 1.0f, "inv_freq: first frequency is 1.0");
    check(fabsf(inv[1] - powf(10000.0f, -1.0f / 16.0f)) < 1e-7f, "inv_freq: second is 10000^(-1/16)");
    check(inv[15] < inv[0], "inv_freq: monotone decreasing");

    /* 3. tables: 3 axes x 16 freqs for each of the 3 rows */
    const int width = 3 * 16;
    float *cos_h = (float *)calloc((size_t)seq * width, sizeof(float));
    float *sin_h = (float *)calloc((size_t)seq * width, sizeof(float));
    check(wubumm_h3_rope_freqs(pos, seq, inv, 16, cos_h, sin_h) == 0, "freqs: build 3x48");

    /* axis t of row 2 must use the FRACTIONAL position: 603.6666... not 603 */
    float angle = (float)pos[6] * inv[1];
    check(cos_h[width + 1] == cosf((float)pos[3] * inv[1]), "freqs: row 1 t-axis uses its own position");
    check(cos_h[2 * width + 1] == cosf(angle), "freqs: row 2 t-axis uses the fractional position");
    check(cos_h[2 * width + 1] != cosf(603.0f * inv[1]), "freqs: fractional clock is NOT truncated to 603");

    /* h axis of row 2 is zero -> cos 1 for every frequency */
    int h_axis_ok = 1;
    for (int i = 0; i < 16; i++)
        if (cos_h[2 * width + 16 + i] != 1.0f || sin_h[2 * width + 16 + i] != 0.0f) h_axis_ok = 0;
    check(h_axis_ok, "freqs: h axis of a zero-height row is identity");

    /* 4. duplicate: the model reads dim d and d+width from the same value */
    float *cos_f = (float *)calloc((size_t)seq * width * 2, sizeof(float));
    float *sin_f = (float *)calloc((size_t)seq * width * 2, sizeof(float));
    check(wubumm_h3_rope_duplicate(cos_h, seq, width, cos_f) == 0, "duplicate: build seq x 96");
    int dup_ok = 1;
    for (int s = 0; s < seq && dup_ok; s++)
        for (int d = 0; d < width; d++)
            if (cos_f[s * width * 2 + d] != cos_h[s * width + d] ||
                cos_f[s * width * 2 + width + d] != cos_h[s * width + d])
                dup_ok = 0;
    check(dup_ok, "duplicate: both halves equal the half table");

    /* 5. error handling */
    double *none = NULL;
    int nseq = 0;
    check(wubumm_h3_rope_load_positions("build/_does_not_exist.txt", &none, &nseq) == -1,
          "positions: missing file is an error");
    check(wubumm_h3_rope_freqs(NULL, 1, inv, 16, cos_h, sin_h) == -1, "freqs: null positions rejected");
    check(wubumm_h3_rope_duplicate(cos_h, 0, width, cos_f) == -1, "duplicate: seq 0 rejected");

    remove(path);
    free(pos);
    free(cos_h);
    free(sin_h);
    free(cos_f);
    free(sin_f);
    printf("\n%s (%d failure(s))\n", failures ? "ROPE UNIT: FAIL" : "ROPE UNIT: PASS", failures);
    return failures ? 1 : 0;
}
