/*
 * tools/test_dav_enc.c - DAV encoder-only test (for PyTorch comparison).
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "wubumm_dav.h"

int main() {
    int N = 48000;
    wubumm_dav_t *dav = wubumm_dav_create("build/dav_weights", N);
    if (!dav) { fprintf(stderr, "FAIL: create\n"); return 1; }

    /* Generate sine wave */
    float *audio = (float *)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++)
        audio[i] = sinf(2.0f * 3.14159265f * 440.0f * i / 24000.0f);

    float *latent = (float *)malloc(64 * 10 * sizeof(float));
    int frames = wubumm_dav_encode(dav, audio, latent, N);
    printf("Frames: %d\n", frames);

    /* Print latent values for comparison */
    printf("Latent (first 64 values):\n");
    for (int i = 0; i < 64 && i < 64*frames; i++)
        printf("  z[%d] = %f\n", i, latent[i]);

    free(audio); free(latent);
    wubumm_dav_destroy(dav);
    return 0;
}
