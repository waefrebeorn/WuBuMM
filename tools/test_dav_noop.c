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
    
    int total_stride = wubumm_dav_total_stride();
    int max_frames = N / total_stride + 10;
    float *latents = (float*)malloc((size_t)max_frames * 64 * sizeof(float));
    int frames = wubumm_dav_encode(dav, audio, latents, N);
    printf("Encoded: %d frames (total_stride=%d)\n", frames, total_stride);
    
    int out_samples = frames * total_stride;
    float *audio_out = (float*)malloc(out_samples * sizeof(float));
    int decoded = wubumm_dav_decode(dav, latents, audio_out, frames);
    printf("Decoded: %d samples\n", decoded);
    
    float rmse = 0;
    int cmp = N < decoded ? N : decoded;
    for (int i = 0; i < cmp; i++) {
        float d = audio[i] - audio_out[i];
        rmse += d*d;
    }
    rmse = sqrtf(rmse / cmp);
    printf("RMSE: %.6f\n", rmse);
    
    int nan_count = 0;
    for (int i = 0; i < decoded; i++) {
        if (isnan(audio_out[i]) || isinf(audio_out[i])) nan_count++;
    }
    printf("NaN/Inf: %d / %d\n", nan_count, decoded);
    
    free(audio); free(latents); free(audio_out);
    wubumm_dav_destroy(dav);
    return 0;
}
