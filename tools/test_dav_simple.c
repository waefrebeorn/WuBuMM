#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_dav.h"

int main() {
    int num_samples = 48000; /* 2 seconds at 24kHz — minimum for encoder */
    wubumm_dav_t *dav = wubumm_dav_create("build/dav_weights", num_samples);
    if (!dav) { fprintf(stderr, "FAIL\n"); return 1; }

    float *audio = (float *)malloc((size_t)num_samples * sizeof(float));
    for (int i = 0; i < num_samples; i++)
        audio[i] = sinf(2.0f * 3.14159265f * 440.0f * i / 24000.0f);

    float *latent = (float *)malloc((size_t)64 * 100 * sizeof(float));
    fprintf(stderr, "Calling encode...\n");
    int frames = wubumm_dav_encode(dav, audio, latent, num_samples);
    fprintf(stderr, "Frames: %d\n", frames);

    if (frames > 0) {
        fprintf(stderr, "First 8 latent: ");
        for (int i = 0; i < 8; i++) fprintf(stderr, "%.4f ", latent[i]);
        fprintf(stderr, "\n");
    }

    free(audio);
    free(latent);
    wubumm_dav_destroy(dav);
    return 0;
}
