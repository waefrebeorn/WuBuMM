/* h3vk2_sched.h — flow-matching Euler ODE sampler for the H3 engine.
 *
 * Mirrors lakonlab/models/diffusions/schedulers/flow_euler_ode.py (FlowEulerODEScheduler) as used by
 * the pi-H3 recipe: num_train_timesteps=1, shift=12.0 (video) / 3.0 (audio), max_raw_t 0.93 (2 steps)
 * or 0.96 (4 steps), final_step_size_scale=0.6, terminal_sigma unset, u-velocity prediction, fp32.
 *
 * The schedule is what makes few-step sampling work: the raw sigmas are placed so the *last* step is
 * `final_step_size_scale` times shorter than the others, and `max_raw_t` starts the walk below the
 * training noise ceiling instead of at 1.0.
 */
#ifndef H3VK2_SCHED_H
#define H3VK2_SCHED_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct h3vk2_sched h3vk2_sched;

/* nsteps: number of sampling steps (2 or 4 for pi-H3). Returns NULL on an invalid configuration. */
h3vk2_sched *h3vk2_sched_create(int nsteps, float shift, float max_raw_t, float min_raw_t,
                                float final_step_size_scale);
void h3vk2_sched_destroy(h3vk2_sched *s);

int h3vk2_sched_steps(const h3vk2_sched *s);

/* sigmas[0..steps]: steps+1 entries, the last one exactly 0 (terminal sigma). */
const float *h3vk2_sched_sigmas(const h3vk2_sched *s, int *n_out);
float h3vk2_sched_sigma(const h3vk2_sched *s, int i);

/* One Euler step for a u-velocity model: x <- x + u * (sigma[i+1] - sigma[i]).
 * `i` runs 0 .. steps-1. Returns 0 on success, -1 on a bad index or null buffer. */
int h3vk2_sched_step_u(const h3vk2_sched *s, float *x, const float *u, size_t n, int i);

#ifdef __cplusplus
}
#endif

#endif /* H3VK2_SCHED_H */
