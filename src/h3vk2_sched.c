/* h3vk2_sched.c — see h3vk2_sched.h and the reference flow_euler_ode.py.
 *
 * Every constant and every arithmetic order here is taken from the reference, not chosen:
 *   set_timesteps(): np.linspace(max_raw_t, tail, nsteps, dtype=np.float32)
 *                    tail = (max_raw_t - min_raw_t) * fss / (nsteps - 1 + fss) + min_raw_t
 *                    sigmas = shift * s / (1 + (shift - 1) * s)      (float32 tensor math)
 *                    self.sigmas = cat([sigmas, 0])
 *   step():          derivative = model_output (prediction_type 'u'); dt = sigma_next - sigma
 *                    prev = sample + derivative * dt
 */
#include "h3vk2_sched.h"

#include <stdlib.h>

struct h3vk2_sched {
    float *sigmas; /* nsteps + 1 entries, terminal 0 */
    int nsteps;
    float shift;
    float max_raw_t;
    float min_raw_t;
    float final_step_size_scale;
};

h3vk2_sched *h3vk2_sched_create(int nsteps, float shift, float max_raw_t, float min_raw_t,
                                float final_step_size_scale) {
    if (nsteps < 1) return NULL;
    /* the tail formula divides by (nsteps - 1 + fss); a non-positive fss has no meaning there */
    if (!(final_step_size_scale > 0.f)) return NULL;
    if (!(max_raw_t > min_raw_t)) return NULL;

    h3vk2_sched *s = (h3vk2_sched *)calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->sigmas = (float *)calloc((size_t)nsteps + 1, sizeof(float));
    if (!s->sigmas) {
        free(s);
        return NULL;
    }
    s->nsteps = nsteps;
    s->shift = shift;
    s->max_raw_t = max_raw_t;
    s->min_raw_t = min_raw_t;
    s->final_step_size_scale = final_step_size_scale;

    /* np.linspace builds the raw grid in float64 and the reference casts to float32 before shifting */
    const double tail = (double)(max_raw_t - min_raw_t) * (double)final_step_size_scale /
                            ((double)(nsteps - 1) + (double)final_step_size_scale) +
                        (double)min_raw_t;
    for (int i = 0; i < nsteps; i++) {
        double raw;
        if (nsteps == 1) {
            raw = (double)max_raw_t;
        } else {
            raw = (double)max_raw_t + (tail - (double)max_raw_t) * (double)i / (double)(nsteps - 1);
        }
        const float t = (float)raw;
        /* float32 arithmetic, matching the torch expression element for element */
        s->sigmas[i] = shift * t / (1.f + (shift - 1.f) * t);
    }
    s->sigmas[nsteps] = 0.f;
    return s;
}

void h3vk2_sched_destroy(h3vk2_sched *s) {
    if (!s) return;
    free(s->sigmas);
    free(s);
}

int h3vk2_sched_steps(const h3vk2_sched *s) { return s ? s->nsteps : 0; }

const float *h3vk2_sched_sigmas(const h3vk2_sched *s, int *n_out) {
    if (!s) {
        if (n_out) *n_out = 0;
        return NULL;
    }
    if (n_out) *n_out = s->nsteps + 1;
    return s->sigmas;
}

float h3vk2_sched_sigma(const h3vk2_sched *s, int i) {
    if (!s || i < 0 || i > s->nsteps) return 0.f;
    return s->sigmas[i];
}

int h3vk2_sched_step_u(const h3vk2_sched *s, float *x, const float *u, size_t n, int i) {
    if (!s || !x || !u || i < 0 || i >= s->nsteps) return -1;
    const float dt = s->sigmas[i + 1] - s->sigmas[i];
    for (size_t k = 0; k < n; k++) x[k] = x[k] + u[k] * dt;
    return 0;
}
