/* h3vk2_dwd_norm_out.c — see h3vk2_dwd_norm_out.h for the reference composition.
 *
 * C11, no globals, one implementation. The modulation table is built once per sampling run;
 * the per-step decode is a gather plus an affine-free LayerNorm.
 */
#include "h3vk2_dwd_norm_out.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct h3vk2_dwd_norm_out {
    int    hidden;
    int    t_dim;
    int    n_rows;
    float  eps;
    float *table;      /* [n_rows][2 * hidden]: scale half, then shift half */
};

static float silu_f(float x) { return x / (1.0f + expf(-x)); }

h3vk2_dwd_norm_out *h3vk2_dwd_norm_out_build(const h3vk2_dwd_norm_out_cfg *cfg,
                                             const h3vk2_dwd_norm_out_w *w,
                                             const float *t_emb, int n_rows)
{
    if (!cfg || !w || !t_emb) return NULL;
    if (cfg->hidden <= 0 || cfg->t_dim <= 0 || n_rows <= 0) return NULL;
    if (!w->linear_w || !w->linear_b) return NULL;

    h3vk2_dwd_norm_out *o = calloc(1, sizeof *o);
    if (!o) return NULL;
    o->hidden = cfg->hidden;
    o->t_dim  = cfg->t_dim;
    o->eps    = cfg->eps;
    o->n_rows = n_rows;

    const size_t per_row = (size_t)2 * (size_t)cfg->hidden;
    o->table = malloc((size_t)n_rows * per_row * sizeof(float));
    if (!o->table) { free(o); return NULL; }

    /* act = silu(t_emb[row]);  out[o] = sum_i W[o][i] * act[i] + b[o] */
    float *act = malloc((size_t)cfg->t_dim * sizeof(float));
    if (!act) { free(o->table); free(o); return NULL; }

    for (int r = 0; r < n_rows; r++) {
        const float *t = t_emb + (size_t)r * (size_t)cfg->t_dim;
        for (int i = 0; i < cfg->t_dim; i++) act[i] = silu_f(t[i]);
        float *dst = o->table + (size_t)r * per_row;
        for (int out = 0; out < 2 * cfg->hidden; out++) {
            const float *row = w->linear_w + (size_t)out * (size_t)cfg->t_dim;
            double acc = (double)w->linear_b[out];
            for (int i = 0; i < cfg->t_dim; i++) acc += (double)row[i] * (double)act[i];
            dst[out] = (float)acc;
        }
    }
    free(act);
    return o;
}

void h3vk2_dwd_norm_out_free(h3vk2_dwd_norm_out *o)
{
    if (!o) return;
    free(o->table);
    free(o);
}

int h3vk2_dwd_norm_out_modulation(const h3vk2_dwd_norm_out *o, int row,
                                  float *scale_out, float *shift_out)
{
    if (!o || !scale_out || !shift_out) return -1;
    if (row < 0 || row >= o->n_rows) return -1;
    const float *r = o->table + (size_t)row * (size_t)2 * (size_t)o->hidden;
    memcpy(scale_out, r, (size_t)o->hidden * sizeof(float));
    memcpy(shift_out, r + o->hidden, (size_t)o->hidden * sizeof(float));
    return 0;
}

int h3vk2_dwd_norm_out_apply(const h3vk2_dwd_norm_out *o, float *x, int rows, int row)
{
    if (!o || !x) return -1;
    if (row < 0 || row >= o->n_rows) return -1;

    const float *r = o->table + (size_t)row * (size_t)2 * (size_t)o->hidden;
    const float *scale = r;
    const float *shift = r + o->hidden;

    if (getenv("DWD_MOD_DEBUG") && row == 0) {
        /* If |shift| dwarfs the normalised tokens, every patch collapses to proj(shift) - a per-position
         * constant - which is exactly the lattice we see. Measure instead of assuming. */
        double ss = 0, sh = 0;
        for (int d = 0; d < o->hidden; d++) { ss += (double)scale[d] * scale[d]; sh += (double)shift[d] * shift[d]; }
        printf("[DWD-MOD] scale rms %.4f  shift rms %.4f  (normalised token rms is 1.0 by construction)\n",
               sqrt(ss / o->hidden), sqrt(sh / o->hidden));
    }

    for (int i = 0; i < rows; i++) {
        float *v = x + (size_t)i * (size_t)o->hidden;
        double mean = 0.0;
        for (int d = 0; d < o->hidden; d++) mean += (double)v[d];
        mean /= (double)o->hidden;

        double var = 0.0;
        for (int d = 0; d < o->hidden; d++) {
            const double t = (double)v[d] - mean;
            var += t * t;
        }
        var /= (double)o->hidden;

        const double inv = 1.0 / sqrt(var + (double)o->eps);
        for (int d = 0; d < o->hidden; d++) {
            const double normed = ((double)v[d] - mean) * inv;
            v[d] = (float)(normed * (1.0 + (double)scale[d]) + (double)shift[d]);
        }
    }
    return 0;
}
