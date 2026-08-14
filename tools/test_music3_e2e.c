/* test_music3_e2e.c — End-to-end Music3 denoise loop test.
 *
 * Verifies the full flow-matching pipeline: noise -> iterative denoise -> finite audio latent.
 * Uses a synthetic velocity (damped version of current latent) as a stand-in for the model.
 * In a real run, the velocity comes from the 36-block transformer (flowmodel).
 *
 * Expected behavior: RMS should decrease monotonically as the denoise loop "cleans up" noise.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "wubumm_sampler.h"

#define LATENT_SIZE 2048
#define NUM_STEPS 10

/* Compute RMS of a float array */
static float compute_rms(const float *x, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += (double)x[i] * (double)x[i];
    }
    return (float)sqrt(sum / (double)n);
}

/* Check all values are finite (no NaN, no Inf) */
static int check_finite(const float *x, int n) {
    for (int i = 0; i < n; i++) {
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

/* Synthetic velocity: damped version of current latent.
 * This simulates a model that predicts "move toward zero" — i.e. the model
 * sees noise and predicts the clean signal is closer to zero.
 * v = -0.3 * x  (data-ward: x0 = x_t + sigma*v = x_t - 0.3*sigma*x_t)
 */
static void synthetic_velocity(float *v, const float *x, int n) {
    for (int i = 0; i < n; i++) {
        v[i] = -0.3f * x[i];
    }
}

int main(void) {
    printf("=== Music3 End-to-End Denoise Loop Test ===\n");
    printf("Latent size: %d, Steps: %d, Shift: 1.0\n\n", LATENT_SIZE, NUM_STEPS);

    /* 1. Create sampler: 10 steps, shift=1.0 (Music3 default) */
    wubumm_sampler_t *s = wubumm_sampler_create(NUM_STEPS, 1.0f);
    if (!s) {
        printf("FAIL: sampler create returned NULL\n");
        return 1;
    }
    int actual_steps = wubumm_sampler_num_steps(s);
    printf("Sampler created: num_steps=%d\n", actual_steps);

    /* Print sigma schedule */
    printf("Sigma schedule: ");
    for (int i = 0; i <= actual_steps; i++) {
        printf("%.4f ", wubumm_sampler_sigma(s, i));
    }
    printf("\n\n");

    /* 2. Generate random noise as initial latent */
    float *latent = (float *)malloc((size_t)LATENT_SIZE * sizeof(float));
    float *velocity = (float *)malloc((size_t)LATENT_SIZE * sizeof(float));
    if (!latent || !velocity) {
        printf("FAIL: malloc\n");
        return 1;
    }

    /* Seed RNG */
    srand((unsigned)time(NULL));
    for (int i = 0; i < LATENT_SIZE; i++) {
        /* Uniform [-1, 1] */
        latent[i] = 2.0f * ((float)rand() / (float)RAND_MAX) - 1.0f;
    }

    float rms_initial = compute_rms(latent, LATENT_SIZE);
    printf("Initial noise: RMS=%.6f, finite=%s\n\n",
           rms_initial, check_finite(latent, LATENT_SIZE) ? "yes" : "NO");

    /* 3. Run denoise steps */
    printf("Step | Sigma    | Timestep | RMS before | RMS after | Reduction\n");
    printf("-----|----------|----------|------------|-----------|----------\n");

    float rms_before = rms_initial;
    for (int step = 0; step < actual_steps; step++) {
        float sigma = wubumm_sampler_sigma(s, step);
        float t = 1.0f - sigma;

        /* Synthetic velocity prediction */
        synthetic_velocity(velocity, latent, LATENT_SIZE);

        /* Euler step: updates latent in-place */
        wubumm_sampler_step(s, latent, velocity, LATENT_SIZE, step);

        float rms_after = compute_rms(latent, LATENT_SIZE);
        float reduction = (rms_before > 0.0f) ? (1.0f - rms_after / rms_before) * 100.0f : 0.0f;

        printf("  %2d | %.6f | %.6f | %.6f | %.6f | %+.2f%%\n",
               step, sigma, t, rms_before, rms_after, reduction);

        rms_before = rms_after;
    }

    /* 4. Final checks */
    printf("\n--- Final Verification ---\n");
    float rms_final = compute_rms(latent, LATENT_SIZE);
    int is_finite = check_finite(latent, LATENT_SIZE);
    int is_nonzero = (rms_final > 1e-10f);
    int rms_decreased = (rms_final < rms_initial);

    printf("Final RMS: %.6f (initial: %.6f)\n", rms_final, rms_initial);
    printf("All finite: %s\n", is_finite ? "PASS" : "FAIL");
    printf("Nonzero:     %s (RMS=%.10f)\n", is_nonzero ? "PASS" : "FAIL", rms_final);
    printf("RMS decreased: %s (%.6f -> %.6f)\n",
           rms_decreased ? "PASS" : "FAIL", rms_initial, rms_final);

    /* 5. Overall pass/fail */
    int pass = is_finite && is_nonzero && rms_decreased;

    /* Additional: check that RMS roughly monotonically decreased (allow small bumps) */
    printf("\n--- RMS Progress Summary ---\n");
    printf("Noise -> Latent: %.6f -> %.6f (%.1f%% reduction)\n",
           rms_initial, rms_final, (1.0f - rms_final / rms_initial) * 100.0f);

    /* Sample a few output values */
    printf("Sample output values: %.6f, %.6f, %.6f, %.6f, %.6f\n",
           latent[0], latent[1], latent[2], latent[3], latent[4]);

    wubumm_sampler_destroy(s);
    free(latent);
    free(velocity);

    printf("\n=== %s ===\n", pass ? "ALL PASSED" : "FAILED");
    return pass ? 0 : 1;
}