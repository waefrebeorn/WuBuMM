/*
 * tools/test_dav_small.c - DAV test with small input.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "wubumm_dav.h"

int main() {
    int N = 8192;  /* exactly 1 frame */
    wubumm_dav_t *dav = wubumm_dav_create("build/dav_weights", N);
    if (!dav) { fprintf(stderr, "FAIL: create\n"); return 1; }

    float *audio = (float *)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++)
        audio[i] = sinf(2.0f * 3.14159265f * 440.0f * i / 24000.0f);

    float *latent = (float *)malloc(64 * 10 * sizeof(float));

    fprintf(stderr, "Encoding %d samples...\n", N);
    int frames = wubumm_dav_encode(dav, audio, latent, N);
    fprintf(stderr, "Frames: %d\n", frames);

    if (frames > 0) {
        int nan_cnt = 0;
        for (int i = 0; i < 64*frames; i++)
            if (!isfinite(latent[i])) nan_cnt++;
        fprintf(stderr, "NaN: %d / %d\n", nan_cnt, 64*frames);
    }

    free(audio); free(latent);
    wubumm_dav_destroy(dav);
    return 0;
}
