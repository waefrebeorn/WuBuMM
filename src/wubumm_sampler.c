/*
 * wubumm_sampler.c — WuBuMM engine: flow-matching Euler sampler.
 *
 * Rectified-flow Euler (eta=0). Matches diffusers MiniMaxH3Scheduler.
 *
 * sigma grid: linspace(1, 0, N) -> shift -> unique_consecutive
 * t = 1 - sigma  (t=1 is clean, t=0 is pure noise)
 * Data-ward velocity: x0 = x_t + sigma * v   (NOTE: + not -)
 * Euler update: x_next = r*x_t + (1-r)*x0, r = sigma_next/sigma
 */
#include "wubumm_sampler.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

struct wubumm_sampler {
    float *sigmas;     /* [num_sigmas] */
    float *timesteps;  /* [num_steps] = 1 - sigmas[:-1] */
    int num_sigmas;
    int num_steps;
    float shift;
};

wubumm_sampler_t *wubumm_sampler_create(int num_steps, float shift){
    if (num_steps < 2) return NULL;
    wubumm_sampler_t *s = (wubumm_sampler_t*)calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->shift = shift;
    /* Build sigma grid: linspace(1, 0, num_steps) -> shift */
    float *sig = (float*)malloc((size_t)num_steps * sizeof(float));
    if (!sig){ free(s); return NULL; }
    int i;
    for (i = 0; i < num_steps; i++){
        float base = (num_steps > 1) ? (1.0f - (float)i / (float)(num_steps - 1)) : 1.0f;
        sig[i] = shift * base / (1.0f + (shift - 1.0f) * base);
    }
    /* Collapse consecutive duplicates (shift compresses near sigma=1) */
    float *sig2 = (float*)malloc((size_t)num_steps * sizeof(float));
    if (!sig2){ free(sig); free(s); return NULL; }
    int m = 0;
    for (i = 0; i < num_steps; i++){
        if (i == 0 || fabsf(sig[i] - sig[i-1]) > 1e-7f){
            sig2[m++] = sig[i];
        }
    }
    free(sig);
    s->num_sigmas = m;
    float *shrunk = (float*)realloc(sig2, (size_t)m * sizeof(float));
    s->sigmas = shrunk ? shrunk : sig2;  /* if realloc fails, original sig2 is still valid */
    s->num_steps = m - 1;  /* terminal sigma has no model eval */
    s->timesteps = (float*)malloc((size_t)s->num_steps * sizeof(float));
    if (!s->timesteps){ free(s->sigmas); free(s); return NULL; }
    for (i = 0; i < s->num_steps; i++) s->timesteps[i] = 1.0f - s->sigmas[i];
    return s;
}

void wubumm_sampler_set_sigmas(wubumm_sampler_t *s, const float *sigmas, int n){
    if (!s || !sigmas || n < 2) return;
    free(s->sigmas); free(s->timesteps);
    s->num_sigmas = n;
    s->sigmas = (float*)malloc((size_t)n * sizeof(float));
    memcpy(s->sigmas, sigmas, (size_t)n * sizeof(float));
    s->num_steps = n - 1;
    s->timesteps = (float*)malloc((size_t)s->num_steps * sizeof(float));
    for (int i = 0; i < s->num_steps; i++) s->timesteps[i] = 1.0f - s->sigmas[i];
}

int wubumm_sampler_num_steps(const wubumm_sampler_t *s){ return s ? s->num_steps : 0; }
float wubumm_sampler_timestep(const wubumm_sampler_t *s, int i){
    return (s && i >= 0 && i < s->num_steps) ? s->timesteps[i] : 0.0f;
}
float wubumm_sampler_sigma(const wubumm_sampler_t *s, int i){
    return (s && i >= 0 && i < s->num_sigmas) ? s->sigmas[i] : 0.0f;
}

void wubumm_sampler_scale_noise(const wubumm_sampler_t *s, float *x_t,
                                const float *x0, const float *noise,
                                float t, int n){
    if (!x_t || !x0 || !noise) return;
    for (int i = 0; i < n; i++) x_t[i] = t * x0[i] + (1.0f - t) * noise[i];
}

void wubumm_sampler_step(const wubumm_sampler_t *s, float *x, const float *v,
                         int n, int step_idx){
    if (!s || !x || !v || step_idx < 0 || step_idx >= s->num_steps) return;
    float sigma = s->sigmas[step_idx];
    float sigma_next = s->sigmas[step_idx + 1];
    float t = 1.0f - sigma;  /* timestep for this step */
    /* x0 = x_t + sigma * v  (data-ward velocity) */
    /* r = sigma_next / sigma */
    /* x_next = r*x_t + (1-r)*x0 */
    if (sigma < 1e-8f){
        /* At sigma=0, x0 = x_t (no noise), so x_next = x_t */
        return;
    }
    float r = sigma_next / sigma;
    for (int i = 0; i < n; i++){
        float x0 = x[i] + sigma * v[i];
        x[i] = r * x[i] + (1.0f - r) * x0;
    }
}

void wubumm_sampler_destroy(wubumm_sampler_t *s){
    if (!s) return;
    free(s->sigmas); free(s->timesteps); free(s);
}
