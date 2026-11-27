/* test_tae_decode.c — verify the C11 TAE decoder before any GPU port is written against it.
 *
 * Checks, in order:
 *   1. the fast conv agrees with an independently written naive reference
 *   2. the Kijai checkpoint builds: 24 input channels, 16x upscale
 *   3. the wrong variant (local 22.7 MB file) is REFUSED rather than silently mis-decoded
 *   4. a decode produces finite output of the right shape, deterministically
 *   5. timing at a small latent size
 *
 * build: cl /O2 /std:c11 /DTAE_TEST_HOOKS /Fe:build\test_tae.exe tests\test_tae_decode.c
 *            src\tae_decode.c src\wubumm_st.c
 */
#include "../src/tae_decode.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int failures = 0;
#define CHECK(cond, msg) do { \
    if (cond) printf("  PASS  %s\n", msg); \
    else { printf("  FAIL  %s\n", msg); failures++; } \
} while (0)

static double now_s(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void fill(unsigned *s, float *p, size_t n, float scale) {
    for (size_t i = 0; i < n; i++) {
        *s = *s * 1664525u + 1013904223u;
        p[i] = ((float)(*s >> 8) / 16777216.0f - 0.5f) * 2.0f * scale;
    }
}

int main(int argc, char **argv) {
    const char *good = argc > 1 ? argv[1] : "build/taeh3_kijai.safetensors";
    const char *bad  = argc > 2 ? argv[2] : "C:/AI_NVMe/models/taeh3.safetensors";

    printf("== 1. conv vs independent naive reference ==\n");
    int rc = tae_selftest_conv();
    CHECK(rc == 0, "conv_apply matches the naive reference (max|diff| <= 1e-5)");

    printf("\n== 2. build the Kijai checkpoint ==\n");
    tae_t *t = tae_open(good);
    CHECK(t != NULL, "tae_open succeeded");
    if (!t) { printf("\n%d failure(s)\n", failures); return 1; }
    tae_dump(t);
    CHECK(tae_channels_in(t) == 24, "input channels == 24 (matches VAE_LATENT)");
    CHECK(tae_upsample_ratio(t) == 16, "upscale == 16x");

    printf("\n== 3. the wrong variant is refused ==\n");
    tae_t *wrong = tae_open(bad);
    CHECK(wrong == NULL, "local 22.7 MB variant refused (chain does not connect)");
    if (wrong) tae_close(wrong);

    printf("\n== 4. decode is finite, correctly shaped, deterministic ==\n");
    const int h = 8, w = 8, C = 24, R = 16;
    size_t outp = (size_t)3 * h * R * w * R;
    float *lat = malloc((size_t)C * h * w * sizeof(float));
    float *o1 = malloc(outp * sizeof(float));
    float *o2 = malloc(outp * sizeof(float));
    unsigned seed = 999u;
    fill(&seed, lat, (size_t)C * h * w, 1.5f);

    double t0 = now_s();
    rc = tae_decode_frame(t, lat, h, w, o1);
    double dt = now_s() - t0;
    CHECK(rc == 0, "decode returned 0");

    int finite = 1; float lo = 1e30f, hi = -1e30f;
    for (size_t i = 0; i < outp; i++) {
        if (!isfinite(o1[i])) finite = 0;
        if (o1[i] < lo) lo = o1[i];
        if (o1[i] > hi) hi = o1[i];
    }
    CHECK(finite, "all output values finite");
    printf("        output range [%.3f, %.3f] across %zu values\n", lo, hi, outp);
    CHECK(hi > lo, "output is not constant (network actually did work)");

    tae_decode_frame(t, lat, h, w, o2);
    CHECK(memcmp(o1, o2, outp * sizeof(float)) == 0, "deterministic across two runs");

    printf("        %dx%d latent -> %dx%d pixels in %.1f ms\n",
           h, w, h * R, w * R, dt * 1000.0);

    printf("\n== 5. timing scaling ==\n");
    for (int side = 8; side <= 32; side *= 2) {
        size_t n_lat = (size_t)C * side * side;
        size_t n_out = (size_t)3 * side * R * side * R;
        float *l = malloc(n_lat * sizeof(float));
        float *o = malloc(n_out * sizeof(float));
        fill(&seed, l, n_lat, 1.5f);
        double a = now_s();
        rc = tae_decode_frame(t, l, side, side, o);
        double b = now_s() - a;
        double px = (double)(side * R) * (double)(side * R);
        printf("        %3d latent -> %4d px: %8.1f ms  (%.2f us/pixel, %d ok)\n",
               side, side * R, b * 1000.0, b * 1e6 / px, rc);
        free(l); free(o);
    }

    free(lat); free(o1); free(o2);
    tae_close(t);

    printf("\n%s (%d failure(s))\n", failures ? "RESULT: FAIL" : "RESULT: PASS", failures);
    return failures ? 1 : 0;
}
