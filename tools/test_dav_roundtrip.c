/*
 * tools/test_dav_roundtrip.c — test DAV encode → decode round-trip.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "wubumm_dav.h"

int main() {
    int N = 48000;
    wubumm_dav_t *dav = wubumm_dav_create("build/dav_weights", N);
    if (!dav) { fprintf(stderr, "FAIL\n"); return 1; }

    float *audio = (float *)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++)
        audio[i] = sinf(2.0f * 3.14159265f * 440.0f * i / 24000.0f);

    float *latent = (float *)malloc(64 * 10 * sizeof(float));
    float *audio_out = (float *)malloc(N * sizeof(float));

    printf("=== DAV Round-Trip Test ===\n");

    /* Encode */
    int frames = wubumm_dav_encode(dav, audio, latent, N);
    printf("Encoded: %d frames\n", frames);
    if (frames <= 0) { fprintf(stderr, "FAIL: encode returned %d\n", frames); return 1; }

    /* Check latent for NaN */
    int nan_count = 0;
    for (int i = 0; i < 64 * frames; i++)
        if (!isfinite(latent[i])) nan_count++;
    printf("Latent NaN count: %d / %d\n", nan_count, 64 * frames);

    /* Decode */
    printf("Decoding %d frames...\n", frames);
    int samples = wubumm_dav_decode(dav, latent, audio_out, frames);
    printf("Decoded: %d samples\n", samples);

    if (samples > 0) {
        /* Check output for NaN */
        int out_nan = 0;
        double sum = 0, sum2 = 0;
        for (int i = 0; i < samples; i++) {
            if (!isfinite(audio_out[i])) out_nan++;
            sum += audio_out[i];
            sum2 += (double)audio_out[i] * audio_out[i];
        }
        printf("Output NaN count: %d / %d\n", out_nan, samples);
        printf("Output: mean=%.6f rms=%.6f\n", sum / samples, sqrt(sum2 / samples));

        /* Print first 8 samples */
        printf("First 8 output: ");
        for (int i = 0; i < 8 && i < samples; i++) printf("%.4f ", audio_out[i]);
        printf("\n");
    }

    free(audio);
    free(latent);
    free(audio_out);
    wubumm_dav_destroy(dav);
    printf("\n=== ROUND-TRIP TEST COMPLETE ===\n");
    return 0;
}
