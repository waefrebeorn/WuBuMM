/* swiglu.h -- Sana-Video 2.0 SwiGLU feed-forward.
 *
 * Mirrors diffusion/model/nets/sana_video2_blocks.py:43-62:
 *   down_proj( silu(gate_proj(x)) * up_proj(x) )
 */
#ifndef WUBU_SANA_SWIGLU_H
#define WUBU_SANA_SWIGLU_H

#include <stdlib.h>
#include <string.h>

#include "nn_ops.h"

typedef struct {
    const float *w_gate, *b_gate, *w_up, *b_up, *w_down, *b_down;
    size_t T, C, FF;
} swiglu_params;

typedef struct {
    float *g, *u, *act, *out;
} swiglu_stages;

static void swiglu_free(swiglu_stages *st)
{
    free(st->g);   st->g = NULL;
    free(st->u);   st->u = NULL;
    free(st->act); st->act = NULL;
    free(st->out); st->out = NULL;
}

static int swiglu_forward(const float *x, const swiglu_params *p, swiglu_stages *st)
{
    memset(st, 0, sizeof *st);
    st->g   = (float *)calloc(p->T * p->FF, sizeof(float));
    st->u   = (float *)calloc(p->T * p->FF, sizeof(float));
    st->act = (float *)calloc(p->T * p->FF, sizeof(float));
    st->out = (float *)calloc(p->T * p->C, sizeof(float));
    if (!st->g || !st->u || !st->act || !st->out) {
        swiglu_free(st);
        return -1;
    }
    linear(x, p->T, p->C, p->w_gate, p->b_gate, p->FF, st->g);
    linear(x, p->T, p->C, p->w_up, p->b_up, p->FF, st->u);
    for (size_t i = 0; i < p->T * p->FF; ++i) {
        st->act[i] = (float)(silu_d((double)st->g[i]) * (double)st->u[i]);
    }
    linear(st->act, p->T, p->FF, p->w_down, p->b_down, p->C, st->out);
    return 0;
}

#endif /* WUBU_SANA_SWIGLU_H */
