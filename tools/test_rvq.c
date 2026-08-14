/*
 * tools/test_rvq.c - RVQ tokenizer test: train on realistic synthetic data.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "wubumm_rvq.h"

int main() {
    srand(42);

    /* Generate synthetic latent data that mimics real Flow-VAE output */
    int T = 5000;  /* ~2 minutes at 40 latents/sec */
    int dim = 64;
    float *latents = (float *)malloc((size_t)T * dim * sizeof(float));

    /* Create structured data: smooth temporal correlations */
    float state[64] = {0};
    for (int t = 0; t < T; t++) {
        for (int d = 0; d < dim; d++) {
            state[d] += ((float)rand() / RAND_MAX - 0.5f) * 0.05f;
            state[d] *= 0.995f;
            latents[t * dim + d] = state[d] +
                sinf(0.001f * t + 0.1f * d) * 0.3f +
                sinf(0.003f * t + 0.07f * d) * 0.15f;
        }
    }

    printf("Generated %d frames of %d-dim latent data (%.1f min at 40Hz)\n",
           T, dim, T / 40.0 / 60.0);

    /* Create and train RVQ */
    rvq_t *rvq = rvq_create();
    rvq_init_random(rvq, latents, T);

    /* Quick test: quantize/dequantize before training */
    float err_before = rvq_compute_error(rvq, latents, T);
    printf("RMSE before training: %.6f\n", err_before);

    /* Train */
    rvq_train(rvq, latents, T, 20);

    /* Evaluate */
    float err_after = rvq_compute_error(rvq, latents, T);
    printf("RMSE after training: %.6f\n", err_after);
    printf("Improvement: %.1fx\n", err_before / err_after);

    /* Test quantize - check code distribution */
    int *codes = (int *)malloc((size_t)8 * T * sizeof(int));
    rvq_quantize(rvq, latents, codes, T);

    /* Count unique codes per layer */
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

    /* Print some codes */
    printf("\nFirst 10 frames of codes:\n");
    for (int t = 0; t < 10; t++) {
        printf("  t=%d: [%d, %d, %d, %d, %d, %d, %d, %d]\n", t,
               codes[0*T+t], codes[1*T+t], codes[2*T+t], codes[3*T+t],
               codes[4*T+t], codes[5*T+t], codes[6*T+t], codes[7*T+t]);
    }

    free(codes);
    free(latents);
    rvq_destroy(rvq);
    return 0;
}
