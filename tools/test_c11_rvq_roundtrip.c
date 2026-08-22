#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "wubumm_dav.h"
#include "wubumm_rvq_quantizer.h"

int main() {
    printf("=== C11 RVQ QUANTIZATION PROOF ===\n\n");
    
    int N = 48000;
    wubumm_dav_t *dav = wubumm_dav_create("build/dav_weights", N);
    if (!dav) return 1;
    printf("[OK] DAV created\n");
    
    float *audio = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) audio[i] = sinf(2.0f * 3.14159265f * 440.0f * i / 24000.0f);
    
    float *latents = (float*)calloc((size_t)N * 64, sizeof(float));
    int frames = wubumm_dav_encode(dav, audio, latents, N);
    printf("[1] Encoded: %d frames\n", frames);
    
    // Check latents
    int nan_count = 0;
    for (int i = 0; i < frames * 64; i++)
        if (!isfinite(latents[i])) nan_count++;
    printf("    NaN: %d / %d\n", nan_count, frames * 64);
    
    if (nan_count == 0) {
        float mn=1e30,mx=-1e30;
        for (int i = 0; i < frames * 64; i++) {
            if (latents[i]<mn)mn=latents[i];
            if (latents[i]>mx)mx=latents[i];
        }
        printf("    Range: [%.4f, %.4f]\n", mn, mx);
    }
    
    // Load RVQ codebooks
    rvq_quantizer_t rq = {0};
    if (rvq_load_codebook(&rq, "build/rvq_codebooks/rvq_codebooks.bin") < 0) {
        fprintf(stderr, "FAIL: load codebooks\n");
        return 1;
    }
    printf("[OK] RVQ codebooks loaded\n");
    
    // Quantize + Dequantize
    int *codes = (int*)calloc((size_t)frames * 8, sizeof(int));
    float *latents_recon = (float*)calloc((size_t)frames * 64, sizeof(float));
    
    for (int t = 0; t < frames; t++) {
        int codes_t[8];
        rvq_quantize(&rq, latents + (size_t)t * 64, codes_t);
        memcpy(codes + (size_t)t * 8, codes_t, 8 * sizeof(int));
    }
    printf("[2] Quantized: %d frames\n", frames);
    
    for (int t = 0; t < frames; t++) {
        rvq_dequantize(&rq, codes + (size_t)t * 8, latents_recon + (size_t)t * 64);
    }
    printf("[3] Dequantized\n");
    
    // Compute RMSE
    double mse = 0;
    int count = 0;
    for (int i = 0; i < frames * 64; i++) {
        if (isfinite(latents[i]) && isfinite(latents_recon[i])) {
            double d = latents[i] - latents_recon[i];
            mse += d * d;
            count++;
        }
    }
    if (count > 0) mse /= count;
    printf("[4] Quantization RMSE: %.6f (%d valid dims)\n", sqrt(mse), count);
    
    // Code range check
    int range_errors = 0;
    for (int t = 0; t < frames; t++) {
        if (codes[t*8] < 0 || codes[t*8] >= 16384) range_errors++;
        for (int l = 1; l < 8; l++)
            if (codes[t*8+l] < 0 || codes[t*8+l] >= 1024) range_errors++;
    }
    printf("    Code range errors: %d\n", range_errors);
    
    // Print first few codes
    printf("    Codes[0]: ");
    for (int l = 0; l < 8; l++) printf("%d ", codes[l]);
    printf("\n");
    
    printf("\n=== C11 PROOF COMPLETE ===\n");
    
    free(audio); free(latents); free(codes); free(latents_recon);
    wubumm_dav_destroy(dav);
    rvq_free(&rq);
    return 0;
}
