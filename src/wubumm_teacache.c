/*
 * wubumm_teacache.c — WuBuMM engine: TeaCache adaptive step skipping.
 *
 * Based on: "It's Time to Cache for Video Diffusion Model" (CVPR 2025).
 * The L1-norm of the transformer's input residual is tracked. When the
 * relative change between consecutive steps falls below a threshold,
 * the step is skipped (previous output reused).
 *
 * For flow-matching models: we monitor the velocity prediction change.
 * Early steps (high noise) make big changes → always compute.
 * Late steps (near clean) make small changes → skip.
 */
#include "wubumm_teacache.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

struct wubumm_teacache {
    float threshold;      /* base skip threshold */
    float cur_threshold;  /* adaptive threshold for current step */
    int steps;            /* total steps */
    int skipped;          /* count of skipped steps */
    int compute_count;    /* count of computed steps */
    float *prev_output;   /* previous step output */
    int prev_cap;         /* capacity of prev_output */
    int initialized;      /* whether prev_output is valid */
};

wubumm_teacache_t *wubumm_teacache_create(float threshold, int steps) {
    if (threshold <= 0 || steps < 2) return NULL;
    wubumm_teacache_t *tc = (wubumm_teacache_t *)calloc(1, sizeof(*tc));
    if (!tc) return NULL;
    tc->threshold = threshold;
    tc->cur_threshold = threshold;
    tc->steps = steps;
    tc->skipped = 0;
    tc->compute_count = 0;
    tc->prev_output = NULL;
    tc->prev_cap = 0;
    tc->initialized = 0;
    return tc;
}

void wubumm_teacache_reset(wubumm_teacache_t *tc) {
    if (!tc) return;
    tc->skipped = 0;
    tc->compute_count = 0;
    tc->initialized = 0;
    tc->cur_threshold = tc->threshold;
}

void wubumm_teacache_adapt(wubumm_teacache_t *tc, int step_idx, int total_steps) {
    if (!tc) return;
    /* Adaptive threshold: scale up as we approach the clean end.
     * Later steps have smaller natural changes, so we need a looser threshold.
     * Polynomial schedule: threshold * (1 + 0.5 * (step/total)^2) */
    float progress = (float)step_idx / (float)(total_steps > 1 ? total_steps - 1 : 1);
    tc->cur_threshold = tc->threshold * (1.0f + 0.5f * progress * progress);
}

int wubumm_teacache_should_skip(wubumm_teacache_t *tc,
                                 const float *current_output,
                                 int n_elements, int step_idx)
{
    if (!tc || !current_output || n_elements <= 0) return 0;

    /* First step always computes */
    if (!tc->initialized) {
        /* Store current output for next comparison */
        if (tc->prev_cap < n_elements) {
            float *p = (float *)realloc(tc->prev_output, (size_t)n_elements * sizeof(float));
            if (!p) return 0; /* fallback: compute */
            tc->prev_output = p;
            tc->prev_cap = n_elements;
        }
        memcpy(tc->prev_output, current_output, (size_t)n_elements * sizeof(float));
        tc->initialized = 1;
        tc->compute_count++;
        return 0;
    }

    /* Compute relative L1 change */
    double l1_change = 0.0;
    double l1_norm = 0.0;
    for (int i = 0; i < n_elements; i++) {
        float diff = current_output[i] - tc->prev_output[i];
        l1_change += fabsf(diff);
        l1_norm += fabsf(current_output[i]);
    }
    float relative = (l1_norm > 1e-8f) ? (float)(l1_change / l1_norm) : 0.0f;

    /* Store current for next comparison */
    if (tc->prev_cap < n_elements) {
        float *p = (float *)realloc(tc->prev_output, (size_t)n_elements * sizeof(float));
        if (!p) return 0;
        tc->prev_output = p;
        tc->prev_cap = n_elements;
    }
    memcpy(tc->prev_output, current_output, (size_t)n_elements * sizeof(float));

    if (relative < tc->cur_threshold) {
        tc->skipped++;
        return 1; /* skip this step */
    }

    tc->compute_count++;
    return 0;
}

int wubumm_teacache_skipped(const wubumm_teacache_t *tc) {
    return tc ? tc->skipped : 0;
}

void wubumm_teacache_destroy(wubumm_teacache_t *tc) {
    if (!tc) return;
    free(tc->prev_output);
    free(tc);
}
