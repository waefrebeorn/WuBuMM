/*
 * tools/test_dav.c — test DAV tokenizer C11 encoder with real weights.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "wubumm_dav.h"

int main(int argc, char **argv) {
    const char *weight_dir = argc > 1 ? argv[1] : "build/dav_weights";
    int max_samples = 48000;  /* 2 seconds at 24kHz — minimum for encoder */

    printf("=== DAV Tokenizer C11 Test ===\n");
    printf("Weight dir: %s\n", weight_dir);

    wubumm_dav_t *dav = wubumm_dav_create(weight_dir, max_samples);
    if (!dav) { fprintf(stderr, "FAIL: cannot create DAV\n"); return 1; }
    printf("DAV created OK, encoding...\n");

    /* Generate test audio: 440 Hz sine wave, 4 seconds */
    int num_samples = 48000;
    float *audio = (float *)malloc((size_t)num_samples * sizeof(float));
    float *latent = (float *)malloc((size_t)64 * 100 * sizeof(float));  /* max 100 frames */
    if (!audio || !latent) { fprintf(stderr, "FAIL: malloc\n"); return 1; }

    for (int i = 0; i < num_samples; i++)
        audio[i] = sinf(2.0f * 3.14159265f * 440.0f * (float)i / 24000.0f);

    printf("Encoding %d samples...\n", num_samples);
    int frames = wubumm_dav_encode(dav, audio, latent, num_samples, NULL);
    if (frames <= 0) { fprintf(stderr, "FAIL: encode returned %d\n", frames); return 1; }

    printf("Encoded: %d frames × 64-dim latent\n", frames);
    printf("Compression: %.1f:1\n", (float)num_samples / frames);

    /* Print latent statistics */
    double sum = 0, sum2 = 0, mn = 1e10, mx = -1e10;
    for (int i = 0; i < 64 * frames; i++) {
        sum += latent[i];
        sum2 += (double)latent[i] * latent[i];
        if (latent[i] < mn) mn = latent[i];
        if (latent[i] > mx) mx = latent[i];
    }
    double mean = sum / (64 * frames);
    double var = sum2 / (64 * frames) - mean * mean;
    printf("Latent: mean=%.4f std=%.4f range=[%.4f, %.4f]\n",
           mean, sqrt(var), mn, mx);

    /* Print first few values */
    printf("First 8 latent values: ");
    for (int i = 0; i < 8 && i < 64 * frames; i++) printf("%.4f ", latent[i]);
    printf("\n");

    free(audio);
    free(latent);
    wubumm_dav_destroy(dav);
    printf("\n=== DAV C11 TEST: PASS ===\n");
    return 0;
}
