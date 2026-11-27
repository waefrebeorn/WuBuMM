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

    /* ---- latent frame transpose ------------------------------------------------------- */
    printf("\n== token-major -> NCHW ==\n");
    {
        enum { TT = 3, HH = 4, WW = 5, CC = 2 };
        const int seq = TT * HH * WW;
        float tok[TT * HH * WW * CC];
        float nchw[CC * HH * WW];

        /* known answer: encode the indices into the value so a swap anywhere is visible */
        for (int t = 0; t < TT; t++)
            for (int h = 0; h < HH; h++)
                for (int w = 0; w < WW; w++)
                    for (int c = 0; c < CC; c++)
                        tok[((t * HH + h) * WW + w) * CC + c] =
                            (float)(c * 100000 + t * 10000 + h * 100 + w);

        tae_latent_frame_to_nchw(tok, TT, HH, WW, CC, 1, nchw);

        int idx_ok = 1;
        for (int c = 0; c < CC && idx_ok; c++)
            for (int h = 0; h < HH && idx_ok; h++)
                for (int w = 0; w < WW && idx_ok; w++) {
                    const float want = (float)(c * 100000 + 1 * 10000 + h * 100 + w);
                    if (nchw[(c * HH + h) * WW + w] != want) idx_ok = 0;
                }
        check(idx_ok, "index-encoded latent puts every value at the right (c,h,w)");

        /* frame 1 must contain frame 1 only: no bleed from neighbouring frames */
        int no_bleed = 1;
        for (int c = 0; c < CC && no_bleed; c++)
            for (int i = 0; i < HH * WW && no_bleed; i++)
                if ((int)(nchw[c * HH * WW + i] / 10000.0f) % 10 != 1) no_bleed = 0;
        check(no_bleed, "no bleed from adjacent frames");

        /* a transposed (h/w swapped) read must be detectable: HH != WW on purpose */
        int hw_distinct = 1;
        for (int c = 0; c < CC && hw_distinct; c++)
            for (int h = 0; h < HH && hw_distinct; h++)
                for (int w = 0; w < WW && hw_distinct; w++) {
                    /* value that an h/w-swapped read would have produced */
                    if (h != w && nchw[(c * HH + h) * WW + w] ==
                        tok[((1 * HH + w) * WW + h) * CC + c]) hw_distinct = 0;
                }
        check(hw_distinct, "h/w transposition is distinguishable (H != W)");
    }

    printf("\n%s (%d failure(s))\n", fails ? "RESULT: FAIL" : "RESULT: PASS", fails);
    return fails ? 1 : 0;
}
