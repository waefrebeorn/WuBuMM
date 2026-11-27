/* test_tae_render.c — known-answer tests for planar -> interleaved RGB.
 *
 * The first case is the one that matters: a pure-red PLANAR image must become a pure-red
 * INTERLEAVED image. If the conversion is missing (planar bytes copied raw), that input renders
 * as three vertical bands - red, then green, then blue - which is exactly the artifact that was
 * mistaken for a decoder bug and cost a session (L81 -> L82).
 *
 * All cases are pure CPU; no device is opened.
 *
 * build: build_tae_render_test.bat
 */
#include "../src/tae_render.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0;

static void check(int cond, const char *what) {
    printf("  %s  %s\n", cond ? "PASS" : "FAIL", what);
    if (!cond) fails++;
}

int main(void) {
    enum { PLANE = 64 };
    float rgb[3 * PLANE];
    unsigned char out[3 * PLANE];

    printf("== planar -> interleaved ==\n");

    /* 1. pure red planar -> pure red everywhere. The canonical trap. */
    for (int i = 0; i < PLANE; i++) { rgb[i] = 1.0f; rgb[PLANE + i] = 0.0f; rgb[2 * PLANE + i] = 0.0f; }
    tae_rgb_planar_to_interleaved(rgb, PLANE, out);
    int all_red = 1;
    for (int i = 0; i < PLANE; i++) {
        if (out[i * 3] != 255 || out[i * 3 + 1] != 0 || out[i * 3 + 2] != 0) { all_red = 0; break; }
    }
    check(all_red, "pure-red planar becomes pure-red interleaved (not 3 bands)");

    /* 2. and pure green / blue, so a channel swap cannot hide behind case 1 */
    for (int i = 0; i < PLANE; i++) { rgb[i] = 0.0f; rgb[PLANE + i] = 1.0f; rgb[2 * PLANE + i] = 0.0f; }
    tae_rgb_planar_to_interleaved(rgb, PLANE, out);
    int all_green = 1;
    for (int i = 0; i < PLANE; i++) {
        if (out[i * 3] != 0 || out[i * 3 + 1] != 255 || out[i * 3 + 2] != 0) { all_green = 0; break; }
    }
    check(all_green, "pure-green planar becomes pure-green interleaved");

    for (int i = 0; i < PLANE; i++) { rgb[i] = 0.0f; rgb[PLANE + i] = 0.0f; rgb[2 * PLANE + i] = 1.0f; }
    tae_rgb_planar_to_interleaved(rgb, PLANE, out);
    int all_blue = 1;
    for (int i = 0; i < PLANE; i++) {
        if (out[i * 3] != 0 || out[i * 3 + 1] != 0 || out[i * 3 + 2] != 255) { all_blue = 0; break; }
    }
    check(all_blue, "pure-blue planar becomes pure-blue interleaved");

    /* 3. clamping and NaN handling */
    for (int i = 0; i < PLANE; i++) {
        rgb[i] = -5.0f;                    /* below range -> 0 */
        rgb[PLANE + i] = 9.0f;             /* above range -> 255 */
        rgb[2 * PLANE + i] = (i == 0) ? NAN : 0.5f;   /* NaN -> 0 */
    }
    tae_rgb_planar_to_interleaved(rgb, PLANE, out);
    check(out[0] == 0 && out[1] == 255 && out[2] == 0, "clamps low, clamps high, NaN -> 0");
    check(out[3] == 0 && out[4] == 255 && out[5] == 128, "mid value rounds to 128");

    /* 4. a horizontal ramp decodes monotonic in the first channel, matching the h3_decode
     *    known-answer test: a renderer must never introduce a reset */
    for (int i = 0; i < PLANE; i++) {
        const float v = (float)i / (float)(PLANE - 1);
        rgb[i] = v; rgb[PLANE + i] = v; rgb[2 * PLANE + i] = v;
    }
    tae_rgb_planar_to_interleaved(rgb, PLANE, out);
    int mono = 1;
    for (int i = 1; i < PLANE; i++) if (out[i * 3] < out[(i - 1) * 3]) { mono = 0; break; }
    check(mono, "ramp stays monotonic (no reset = no plane interleaving)");

    /* 5. matches a naive reference written independently */
    unsigned r = 12345u;
    for (int i = 0; i < 3 * PLANE; i++) {
        r = r * 1664525u + 1013904223u;
        rgb[i] = (float)(r >> 8) / 16777216.0f * 1.6f - 0.3f;   /* includes out-of-range values */
    }
    tae_rgb_planar_to_interleaved(rgb, PLANE, out);
    int same = 1;
    for (int i = 0; i < PLANE && same; i++) {
        for (int c = 0; c < 3; c++) {
            float v = rgb[c * PLANE + i];
            int want = (int)((v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v)) * 255.0 + 0.5);
            if (out[i * 3 + c] != want) { same = 0; break; }
        }
    }
    check(same, "matches an independent naive reference");

    printf("\n%s (%d failure(s))\n", fails ? "RESULT: FAIL" : "RESULT: PASS", fails);
    return fails ? 1 : 0;
}
