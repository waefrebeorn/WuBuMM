#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "wubumm_dav.h"

int main() {
    int N = 48000;
    wubumm_dav_t *dav = wubumm_dav_create("build/dav_weights", N);
    if (!dav) return 1;

    float *audio = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) audio[i] = 0.5f * sinf(2.0f * 3.14159265f * 440.0f * i / 24000.0f);

    int total_stride = wubumm_dav_total_stride();
    int max_frames = N / total_stride + 10;
    float *latents = (float*)calloc((size_t)max_frames * 64, sizeof(float));
    float *preflow_latents = (float*)calloc((size_t)max_frames * 64, sizeof(float));
    float *audio_out = (float*)malloc(N * sizeof(float));

    printf("=== DAV Round-Trip Test ===\n");
    printf("Pipeline: audio → encode → flow_fwd → decode → audio\n\n");

    /* Encode (output both post-flow and pre-flow latents) */
    int frames = wubumm_dav_encode(dav, audio, latents, N, preflow_latents);
    printf("Encoded: %d frames\n", frames);

    /* Check pre-flow latents (posterior) */
    {
        int nan_count = 0;
        float mn=1e30,mx=-1e30;
        for (int i = 0; i < frames * 64; i++) {
            if (!isfinite(preflow_latents[i])) nan_count++;
            if (preflow_latents[i]<mn)mn=preflow_latents[i];
            if (preflow_latents[i]>mx)mx=preflow_latents[i];
        }
        printf("Pre-flow (posterior): NaN=%d, range=[%.4f, %.4f]\n", nan_count, mn, mx);
    }

    /* Check post-flow latents (prior) — this is what the decoder expects */
    {
        int nan_count = 0;
        float mn=1e30,mx=-1e30;
        for (int i = 0; i < frames * 64; i++) {
            if (!isfinite(latents[i])) nan_count++;
            if (latents[i]<mn)mn=latents[i];
            if (latents[i]>mx)mx=latents[i];
        }
        printf("Post-flow (prior): NaN=%d, range=[%.4f, %.4f]\n", nan_count, mn, mx);
    }

    /* Decode using POST-FLOW latent (prior) — the correct input for the decoder */
    int out_samples = frames * total_stride;
    int decoded = wubumm_dav_decode(dav, latents, audio_out, frames);
    printf("Decoded: %d samples\n", decoded);

    if (decoded > 0) {
        /* Check output */
        int out_nan = 0;
        double sum = 0, sum2 = 0;
        for (int i = 0; i < decoded; i++) {
            if (!isfinite(audio_out[i])) out_nan++;
            sum += audio_out[i];
            sum2 += (double)audio_out[i] * audio_out[i];
        }
        printf("Output NaN: %d / %d\n", out_nan, decoded);
        if (out_nan == 0) {
            printf("Output: mean=%.6f rms=%.6f\n", sum/decoded, sqrt(sum2/decoded));

            /* Compare with original */
            int cmp = N < decoded ? N : decoded;
            double rmse = 0;
            for (int i = 0; i < cmp; i++) {
                double d = audio[i] - audio_out[i];
                rmse += d*d;
            }
            rmse = sqrt(rmse / cmp);
            printf("RMSE: %.6f\n", rmse);
        } else {
            /* Print first few output values */
            printf("First 8 output: ");
            for (int i = 0; i < 8 && i < decoded; i++) printf("%.4f ", audio_out[i]);
            printf("\n");
        }
    }

    free(audio); free(latents); free(preflow_latents); free(audio_out);
    wubumm_dav_destroy(dav);
    printf("\n=== ROUND-TRIP TEST COMPLETE ===\n");
    return 0;
}
