/* wubumm_h3_time.c — see the header for the reference each function is pinned to. */
#include "wubumm_h3_time.h"

#include <math.h>

int wubumm_h3_sigmas_shifted(int points, float shift, float *sigmas, int cap)
{
    if (!sigmas || points < 2 || points > WUBUMM_H3_MAX_SIGMAS || cap < points + 1) return -1;
    if (!(shift > 0.0f)) return -1;

    /* torch.linspace(1.0, 0.0, points, dtype=float32): step computed in double, values cast to f32. */
    const double step = -1.0 / (double)(points - 1);
    int n = 0;
    for (int i = 0; i < points; i++) {
        /* torch.linspace pins its endpoints exactly; a naive 1 + i*step lands on -2.2e-16 at the tail
         * and would make the schedule grow an extra entry instead of reaching 0. */
        float base = (i == 0) ? 1.0f : (i == points - 1) ? 0.0f : (float)(1.0 + (double)i * step);
        /* shifted = shift * base / (1 + (shift - 1) * base), all in f32 like the torch tensor math */
        float num = shift * base;
        float den = 1.0f + (shift - 1.0f) * base;
        float s = num / den;
        /* torch.unique_consecutive: neighbouring duplicates collapse */
        if (n > 0 && sigmas[n - 1] == s) continue;
        sigmas[n++] = s;
    }
    if (points > 1 && sigmas[n - 1] > 0.0f) {
        if (n >= cap) return -1;
        sigmas[n++] = 0.0f;
    }
    return n;
}

void wubumm_h3_t_embed(const float *table, int grid, int k, float t, float *out)
{
    if (!table || !out || grid < 2 || k <= 0) return;
    float tc = t;
    if (!(tc > 0.0f)) tc = 0.0f;          /* also catches NaN */
    if (tc > 1.0f) tc = 1.0f;

    float pos = tc * (float)(grid - 1);
    int lower = (int)floorf(pos);
    if (lower > grid - 2) lower = grid - 2;   /* t = 1 stays on the last interval */
    if (lower < 0) lower = 0;
    float w = pos - (float)lower;

    const float *a = table + (size_t)lower * (size_t)k;
    const float *b = a + k;
    /* torch.lerp(start, end, weight) == start + weight * (end - start) */
    for (int j = 0; j < k; j++) out[j] = a[j] + w * (b[j] - a[j]);
}

void wubumm_h3_velocity_to_x0(const float *x, const float *v, float sigma, float *x0, size_t n)
{
    if (!x || !v || !x0) return;
    for (size_t i = 0; i < n; i++) x0[i] = x[i] - sigma * v[i];
}

int wubumm_h3_euler_step(float *state, const float *denoised, float sigma_curr, float sigma_next,
                         size_t n)
{
    if (!state || !denoised) return -1;
    if (sigma_curr < 0.0f || sigma_next < 0.0f) return -1;
    if (sigma_curr == 0.0f) return sigma_next == 0.0f ? 0 : -1;
    const float ratio = sigma_next / sigma_curr;
    for (size_t i = 0; i < n; i++)
        state[i] = ratio * state[i] + (1.0f - ratio) * denoised[i];
    return 0;
}
