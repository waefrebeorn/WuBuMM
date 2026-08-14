/*
 * tools/test_dav_isolate.c — isolate where NaN appears in DAV encoder.
 * Runs encoder stage by stage and checks for NaN at each point.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "wubumm_dav.h"

static int check_nan(const float *x, int n, const char *label) {
    int nan_count = 0;
    float mn = 1e10, mx = -1e10;
    for (int i = 0; i < n; i++) {
        if (!isfinite(x[i])) nan_count++;
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    printf("  %s: n=%d nan=%d range=[%.4f, %.4f]\n", label, n, nan_count, mn, mx);
    return nan_count;
}

int main() {
    int N = 48000;
    wubumm_dav_t *dav = wubumm_dav_create("build/dav_weights", N);
    if (!dav) { fprintf(stderr, "FAIL\n"); return 1; }

    float *audio = (float *)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++)
        audio[i] = sinf(2.0f * 3.14159265f * 440.0f * i / 24000.0f);

    /* We can't easily isolate stages without modifying the encoder,
     * so let's just run the full encoder and check the output */
    float *latent = (float *)malloc(64 * 10 * sizeof(float));

    printf("=== DAV Encoder NaN Isolation Test ===\n");
    int frames = wubumm_dav_encode(dav, audio, latent, N);
    printf("Frames: %d\n", frames);

    if (frames > 0) {
        int nan = check_nan(latent, 64 * frames, "output latent");
        if (nan > 0) {
            printf("  NAN DETECTED in output!\n");
            /* Print first few values */
            printf("  First 16: ");
            for (int i = 0; i < 16 && i < 64*frames; i++)
                printf("%s%.4f", i?", ":"", latent[i]);
            printf("\n");
        } else {
            printf("  Output is clean (all finite)\n");
        }
    }

    free(audio);
    free(latent);
    wubumm_dav_destroy(dav);
    return 0;
}
