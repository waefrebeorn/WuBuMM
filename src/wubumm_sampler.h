/*
 * wubumm_sampler.h — WuBuMM engine: flow-matching Euler sampler.
 *
 * Rectified-flow Euler (eta=0) sampler for Music3 and H3.
 * Matches diffusers scheduling_minimax_h3.py:
 *   sigma grid: linspace(1, 0, N) -> exponential shift sigma' = s*sigma/(1+(s-1)*sigma)
 *   timestep t = 1 - sigma  (t=1 is clean)
 *   model predicts DATA-WARD velocity: x0 = x_t + sigma * v
 *   Euler update: x_next = r*x_t + (1-r)*x0, r = sigma_next / sigma
 *
 * Pure C11, self-contained.
 */
#ifndef WUBUMM_SAMPLER_H
#define WUBUMM_SAMPLER_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_sampler wubumm_sampler_t;

/* Create a sampler. shift=1.0 for no shift (Music3), 12.0/3.0 for H3 video/audio. */
wubumm_sampler_t *wubumm_sampler_create(int num_steps, float shift);

/* Set custom sigmas (strictly decreasing, ending at 0). */
void wubumm_sampler_set_sigmas(wubumm_sampler_t *s, const float *sigmas, int n);

/* Get the number of model evaluations (num_sigmas - 1). */
int wubumm_sampler_num_steps(const wubumm_sampler_t *s);

/* Get the i-th timestep t = 1 - sigma[i]. */
float wubumm_sampler_timestep(const wubumm_sampler_t *s, int i);

/* Get sigma[i]. */
float wubumm_sampler_sigma(const wubumm_sampler_t *s, int i);

/* Scale clean sample to noise level: x_t = t*x0 + (1-t)*noise. */
void wubumm_sampler_scale_noise(const wubumm_sampler_t *s, float *x_t,
                                const float *x0, const float *noise,
                                float t, int n);

/* One Euler step. x and v both length n. v = model velocity at timestep.
 * Writes next x into x (in-place). step_idx = which step (0-based). */
void wubumm_sampler_step(const wubumm_sampler_t *s, float *x, const float *v,
                         int n, int step_idx);

/* Free. */
void wubumm_sampler_destroy(wubumm_sampler_t *s);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_SAMPLER_H */
