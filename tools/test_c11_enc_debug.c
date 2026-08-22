#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_dav.h"
int main() {
    int N = 48000;
    wubumm_dav_t *dav = wubumm_dav_create("build/dav_weights", N);
    if (!dav) return 1;
    float *audio = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) audio[i] = 0.5f * sinf(2.0f * 3.14159265f * 440.0f * i / 24000.0f);
    
    float *latents = (float*)calloc(N * 64, sizeof(float));
    int frames = wubumm_dav_encode(dav, audio, latents, N);
    printf("Frames: %d\n", frames);
    
    // Check for NaN
    int nan_count = 0;
    for (int i = 0; i < frames * 64; i++) {
        if (!isfinite(latents[i])) nan_count++;
    }
    printf("NaN/Inf: %d / %d\n", nan_count, frames * 64);
    
    if (nan_count == 0 && frames > 0) {
        float mn=1e30, mx=-1e30;
        for (int i = 0; i < frames * 64; i++) {
            if (latents[i] < mn) mn = latents[i];
            if (latents[i] > mx) mx = latents[i];
        }
        printf("Range: [%.4f, %.4f]\n", mn, mx);
        printf("First 8: ");
        for (int i = 0; i < 8 && i < frames*64; i++) printf("%.4f ", latents[i]);
        printf("\n");
    } else {
        // Print first few values
        printf("First 20 values: ");
        for (int i = 0; i < 20 && i < frames*64; i++) printf("%.4f ", latents[i]);
        printf("\n");
    }
    
    free(audio); free(latents);
    wubumm_dav_destroy(dav);
    return 0;
}
