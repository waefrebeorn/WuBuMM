/* test_latent_pin.c - verifies the pin math bit-exactly, not approximately. */
#include "../src/h3_latent_pin.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("FAIL: %s\n", msg); fails++; } } while (0)

int main(void) {
    const size_t T = 3, H = 8, W = 5;      /* small canvas, same 3D shape as a latent */
    const size_t n = T * H * W;
    float *lat = (float *)malloc(n * sizeof(float));
    float *pin = (float *)malloc(n * sizeof(float));
    float *snapshot = (float *)malloc(n * sizeof(float));
    if (!lat || !pin || !snapshot) { printf("FAIL: alloc\n"); return 1; }

    /* pinned = top 3 rows (the source strip), generated = rows 3..7 */
    for (size_t i = 0; i < n; ++i) { lat[i] = -1.0f; pin[i] = (float)(i * 3 + 1); }

    h3_pin_t *p = h3_pin_create(T, H, W, 0, 3);
    CHECK(p != NULL, "create");
    CHECK(h3_pin_apply(p, lat, pin) == T * 3 * W, "apply returns exact element count");

    /* 1. pinned rows must equal the source BIT-EXACTLY */
    int exact = 1;
    for (size_t t = 0; t < T; ++t)
        for (size_t r = 0; r < 3; ++r)
            if (memcmp(&lat[(t * H + r) * W], &pin[(t * H + r) * W], W * sizeof(float)) != 0) exact = 0;
    CHECK(exact, "pinned region is byte-identical to source");

    /* 2. generated rows must be untouched - no bleed across the boundary */
    int untouched = 1;
    for (size_t t = 0; t < T; ++t)
        for (size_t r = 3; r < H; ++r)
            for (size_t c = 0; c < W; ++c)
                if (lat[(t * H + r) * W + c] != -1.0f) untouched = 0;
    CHECK(untouched, "generated region untouched by the pin");

    /* 3. the sampler mangles everything, then a re-pin must restore the strip exactly.
     *    This is the step that makes swapping work: pinning only at t=0 is not enough. */
    memcpy(snapshot, lat, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) lat[i] = lat[i] * 0.37f + 12.5f;
    h3_pin_apply(p, lat, pin);
    /* Only the PINNED strip must be restored. The generated region is supposed to keep the solver's
     * output - comparing the whole buffer here was a bug in this test, not in the module. */
    {
        int restored = 1;
        for (size_t t = 0; t < T; ++t)
            if (memcmp(&lat[(t * H + 0) * W], &snapshot[(t * H + 0) * W], 3 * W * sizeof(float)) != 0) restored = 0;
        CHECK(restored, "re-pin after a solver step restores the pinned strip exactly");
    }

    /* 4. NaN in the generated region must not contaminate the pinned strip */
    lat[(T * H - 1) * W] = NAN;
    h3_pin_apply(p, lat, pin);
    CHECK(memcmp(&lat[0], &pin[0], 3 * W * sizeof(float)) == 0, "pinned strip survives NaN elsewhere");

    /* 5. fraction */
    double f = h3_pin_generated_fraction(p);
    CHECK(fabs(f - 0.625) < 1e-12, "generated fraction is 5/8");

    /* 6. inverted pin is rejected rather than silently doing nothing */
    CHECK(h3_pin_create(T, H, W, 5, 3) == NULL, "inverted range rejected");

    /* --- token-level variant, which is what the engine uses: [frames][rows][cols][channels] --- */
    {
        const size_t F = 2, R = 4, C2 = 3, CH = 2;      /* 24 tokens x 2 channels */
        const size_t tn = F * R * C2 * CH;
        float *tl = (float *)malloc(tn * sizeof(float));
        float *tp = (float *)malloc(tn * sizeof(float));
        for (size_t i = 0; i < tn; ++i) { tl[i] = -9.0f; tp[i] = (float)i; }
        h3_pin_t *tk = h3_pin_create_tokens(F, R, C2, 2);   /* pin top 2 of 4 rows per frame */
        CHECK(tk != NULL, "token pin create");
        size_t got = h3_pin_apply_tokens(tk, tl, tp, CH);
        CHECK(got == F * 2 * C2, "token pin returns exact token count (2x2x3=12)");
        /* pinned band of frame 0 = top 2 of 4 rows x 3 cols x 2 ch = 12 floats */
        CHECK(memcmp(tl, tp, 2 * C2 * CH * sizeof(float)) == 0, "frame 0 pinned band byte-identical");
        CHECK(tl[(1 * R * C2 + 2 * C2) * CH] == -9.0f, "generated band untouched in token layout");
        CHECK(memcmp(&tl[(1 * R * C2) * CH], &tp[(1 * R * C2) * CH], 2 * C2 * CH * sizeof(float)) == 0,
              "frame 1 pinned band byte-identical (per-frame indexing is correct)");
        h3_pin_destroy(tk);
        free(tl); free(tp);
    }

    h3_pin_destroy(p);
    free(lat); free(pin); free(snapshot);
    printf(fails ? "PIN TEST: %d FAILURES\n" : "PIN TEST: ALL PASS\n", fails);
    return fails ? 1 : 0;
}
