/* test_vocoder_debug.c — Test vocoder with simple input */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "wubumm_vocoder.h"

int main(int argc, char **argv) {
    const char *voc_dir = argc > 1 ? argv[1] : "D:/WuBuMM_build/vocoder_weights";

    int n_frames = 16;
    int total_samples = n_frames * 512;

    printf("=== Vocoder Debug Test ===\n");
    printf("Loading vocoder from %s\n", voc_dir);
    printf("max_samples = %d\n", total_samples);

    wubumm_vocoder_t *voc = wubumm_vocoder_create(voc_dir, total_samples);
    if (!voc) { printf("FAIL: vocoder create\n"); return 1; }
    printf("Vocoder created OK\n");

    /* Create simple latent (small values) */
    float *latent = calloc(128 * n_frames, sizeof(float));
    for (int i = 0; i < 128 * n_frames; i++)
        latent[i] = 0.01f * ((float)(i % 100) / 100.0f - 0.5f);

    float *audio = calloc(total_samples, sizeof(float));

    printf("Calling vocoder_decode(%d frames)...\n", n_frames);
    fflush(stdout);
    int samples = wubumm_vocoder_decode(voc, latent, audio, n_frames);
    printf("Returned %d samples\n", samples);

    /* Check output */
    int finite = 1; double rms = 0;
    for (int i = 0; i < samples; i++) {
        if (!isfinite(audio[i])) finite = 0;
        rms += (double)audio[i]*audio[i];
    }
    rms = sqrt(rms/samples);
    printf("Output: finite=%d rms=%.6f\n", finite, rms);

    free(latent); free(audio);
    wubumm_vocoder_destroy(voc);
    printf("=== DONE ===\n");
    return 0;
}
