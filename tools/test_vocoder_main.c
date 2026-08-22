#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_vocoder.h"

int main() {
    int max_samples = 65536;
    wubumm_vocoder_t *v = wubumm_vocoder_create("build/vocoder_weights", max_samples);
    if (!v) { fprintf(stderr, "FAIL: vocoder create\n"); return 1; }
    printf("[OK] Vocoder created\n");
    
    /* Generate random latent (128 channels, 4 frames) */
    int num_frames = 4;
    float *latent = (float *)calloc(128 * num_frames, sizeof(float));
    for (int i = 0; i < 128 * num_frames; i++)
        latent[i] = ((float)(rand() % 1000) / 1000.0f - 0.5f) * 0.2f;
    
    float *audio = (float *)calloc(max_samples, sizeof(float));
    
    int samples = wubumm_vocoder_decode(v, latent, audio, num_frames);
    printf("Decoded: %d samples\n", samples);
    
    if (samples > 0) {
        int nan_count = 0;
        double sum = 0, sum2 = 0;
        for (int i = 0; i < samples; i++) {
            if (!isfinite(audio[i])) nan_count++;
            sum += audio[i];
            sum2 += (double)audio[i] * audio[i];
        }
        printf("NaN: %d / %d\n", nan_count, samples);
        printf("Output: mean=%.6f rms=%.6f\n", sum/samples, sqrt(sum2/samples));
        printf("First 8: ");
        for (int i = 0; i < 8 && i < samples; i++) printf("%.4f ", audio[i]);
        printf("\n");
    }
    
    free(latent); free(audio);
    wubumm_vocoder_destroy(v);
    printf("\n=== VOCODER C11 TEST COMPLETE ===\n");
    return 0;
}
