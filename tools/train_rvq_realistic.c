/*
 * tools/train_rvq_realistic.c - Train RVQ on synthetic Flow-VAE-like latents.
 * Generates latents with realistic statistics, trains RVQ, saves codebooks.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubumm_rvq.h"

/* Generate synthetic latents that mimic Flow-VAE encoder output:
 * - 64 channels with different frequency characteristics
 * - Temporal smoothness (latents change slowly over time)
 * - Hierarchical structure: coarse channels + fine detail channels
 * - Gaussian-like distribution with per-channel variance
 */
static void generate_realistic_latents(float *latents, int T, int dim) {
    /* Per-channel parameters */
    float freq[64], phase[64], amp[64], decay[64];
    for (int d = 0; d < dim; d++) {
        freq[d] = 0.001f + 0.01f * ((float)rand() / RAND_MAX);
        phase[d] = 2.0f * 3.14159265f * ((float)rand() / RAND_MAX);
        /* Lower channels have higher amplitude (coarse structure) */
        amp[d] = 0.5f / (1.0f + 0.05f * d);
        decay[d] = 0.99f + 0.009f * ((float)rand() / RAND_MAX);
    }

    /* State for random walk */
    float state[64];
    memset(state, 0, sizeof(state));

    for (int t = 0; t < T; t++) {
        for (int d = 0; d < dim; d++) {
            /* Random walk component */
            state[d] = state[d] * decay[d] + ((float)rand() / RAND_MAX - 0.5f) * 0.1f;

            /* Sinusoidal components (musical structure) */
            float val = state[d];
            val += amp[d] * sinf(freq[d] * t + phase[d]);
            val += amp[d] * 0.3f * sinf(freq[d] * 2.7f * t + phase[d] * 1.3f);
            val += amp[d] * 0.1f * sinf(freq[d] * 5.1f * t + phase[d] * 0.7f);

            /* Add noise */
            val += ((float)rand() / RAND_MAX - 0.5f) * 0.02f;

            latents[t * dim + d] = val;
        }
    }
}

/* Compute per-channel statistics */
static void compute_stats(const float *latents, int T, int dim) {
    for (int d = 0; d < dim; d++) {
        float mean = 0, var = 0;
        for (int t = 0; t < T; t++)
            mean += latents[t * dim + d];
        mean /= T;
        for (int t = 0; t < T; t++) {
            float diff = latents[t * dim + d] - mean;
            var += diff * diff;
        }
        var /= T;
        if (d < 8 || d == dim - 1)
            printf("  ch[%d]: mean=%.4f, std=%.4f\n", d, mean, sqrtf(var));
    }
    printf("  ... (showing first 8 + last channel)\n");
}

int main() {
    srand(42);

    /* Generate realistic latent data: ~30 minutes at 40 latents/sec */
    int T = 72000;  /* 30 min * 60 sec * 40 Hz */
    int dim = 64;

    printf("Generating %d frames of realistic Flow-VAE latents (%.1f min at 40Hz)...\n",
           T, T / 40.0 / 60.0);

    float *latents = (float *)malloc((size_t)T * dim * sizeof(float));
    if (!latents) { fprintf(stderr, "OOM\n"); return 1; }

    generate_realistic_latents(latents, T, dim);

    printf("\nPer-channel statistics:\n");
    compute_stats(latents, T, dim);

    /* Create RVQ */
    rvq_t *rvq = rvq_create();
    rvq_init_random(rvq, latents, T);

    /* Evaluate before training */
    float err_before = rvq_compute_error(rvq, latents, T);
    printf("\nRMSE before training: %.6f\n", err_before);

    /* Train all layers */
    rvq_train(rvq, latents, T, 50);

    /* Evaluate after training */
    float err_after = rvq_compute_error(rvq, latents, T);
    printf("\nRMSE after training: %.6f\n", err_after);
    printf("Improvement: %.1fx\n", err_before / err_after);

    /* Check code utilization */
    int *codes = (int *)malloc((size_t)8 * T * sizeof(int));
    rvq_quantize(rvq, latents, codes, T);

    printf("\nCode utilization per layer:\n");
    for (int l = 0; l < 8; l++) {
        int *used = (int *)calloc(rvq->num_codes[l], sizeof(int));
        for (int t = 0; t < T; t++)
            used[codes[l * T + t]] = 1;
        int unique = 0;
        for (int i = 0; i < rvq->num_codes[l]; i++)
            if (used[i]) unique++;
        printf("  Layer %d: %d / %d codes used (%.1f%%)\n",
               l, unique, rvq->num_codes[l], 100.0f * unique / rvq->num_codes[l]);
        free(used);
    }

    /* Save codebooks to disk */
    printf("\nSaving codebooks...\n");
    for (int l = 0; l < 8; l++) {
        char fname[256];
        snprintf(fname, sizeof(fname), "build/rvq_codebooks/codebook_%d.bin", l);
        FILE *f = fopen(fname, "wb");
        if (f) {
            fwrite(rvq->codebook[l], sizeof(float), rvq->num_codes[l] * 64, f);
            fclose(f);
            printf("  Saved %s (%d x 64)\n", fname, rvq->num_codes[l]);
        }
    }

    /* Save some sample codes */
    FILE *f = fopen("build/rvq_codes_sample.bin", "wb");
    if (f) {
        /* Save first 1000 frames of codes */
        int sample_T = 1000;
        fwrite(codes, sizeof(int), 8 * sample_T, f);
        fclose(f);
        printf("  Saved sample codes (8 x %d)\n", sample_T);
    }

    free(codes);
    free(latents);
    rvq_destroy(rvq);

    printf("\n=== RVQ training complete ===\n");
    return 0;
}
