/*
 * wubumm_h3norm.c — MiniMax H3 hyperbolic activation for WuBuMM.
 *
 * Self-contained C11 module.
 *
 *   gate = SiLU(W_gate * x + b_gate)
 *   up   = tanh(W_up  * x + b_up)
 *   out  = gate * up
 *
 * Ripped from wubuwizard (wubu_h3_norm) into the WuBuMM native path.
 * NOTE: fixed a bug in the original — it called tanf() (ordinary tangent)
 * on the up branch instead of tanhf() (hyperbolic tangent). H3's innovation
 * is the hyperbolic branch, so the correct call is tanhf().
 */
#include "wubumm_h3norm.h"
#include "wubumm_nf4.h"

#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

struct wubumm_h3norm {
    /* F32 weights — either direct pointers (caller-owned) or NULL. */
    const float *gate_w;   /* [out_dim, in_dim] */
    const float *gate_b;   /* [out_dim] or NULL */
    const float *up_w;     /* [out_dim, in_dim] — tanh branch */
    const float *up_b;     /* [out_dim] or NULL */

    /* NF4 raw sources (used if F32 ptrs are NULL). */
    const unsigned char *gate_raw;
    const unsigned char *up_raw;
    float gate_scale;
    float up_scale;
    long  in_dim;
    long  out_dim;
    int   nf4;             /* 1 = weights are NF4 packed */

    /* Working buffers. */
    float *buf_gate;       /* dequantized gate row (out_dim) */
    float *buf_up;         /* dequantized up row (out_dim) */
    float *buf_x;          /* projected input rows (out_dim) */
};

wubumm_h3norm_t *wubumm_h3norm_init(const float *gate_w, const float *gate_b,
                                    const float *up_w, const float *up_b,
                                    long in_dim, long out_dim)
{
    if (!gate_w || !up_w || in_dim <= 0 || out_dim <= 0) return NULL;

    wubumm_h3norm_t *ctx = (wubumm_h3norm_t *)calloc(1, sizeof(wubumm_h3norm_t));
    if (!ctx) return NULL;

    ctx->gate_w = gate_w;
    ctx->gate_b = gate_b;
    ctx->up_w   = up_w;
    ctx->up_b   = up_b;
    ctx->in_dim  = in_dim;
    ctx->out_dim = out_dim;
    ctx->nf4     = 0;

    ctx->buf_gate = (float *)malloc((size_t)out_dim * sizeof(float));
    ctx->buf_up   = (float *)malloc((size_t)out_dim * sizeof(float));
    ctx->buf_x    = (float *)malloc((size_t)out_dim * sizeof(float));

    if (!ctx->buf_gate || !ctx->buf_up || !ctx->buf_x) {
        wubumm_h3norm_close(ctx);
        return NULL;
    }
    return ctx;
}

wubumm_h3norm_t *wubumm_h3norm_init_nf4(const unsigned char *gate_raw,
                                        float gate_scale,
                                        const unsigned char *up_raw,
                                        float up_scale,
                                        long in_dim, long out_dim)
{
    if (!gate_raw || !up_raw || in_dim <= 0 || out_dim <= 0) return NULL;

    wubumm_h3norm_t *ctx = (wubumm_h3norm_t *)calloc(1, sizeof(wubumm_h3norm_t));
    if (!ctx) return NULL;

    ctx->gate_raw   = gate_raw;
    ctx->up_raw     = up_raw;
    ctx->gate_scale = gate_scale;
    ctx->up_scale   = up_scale;
    ctx->in_dim     = in_dim;
    ctx->out_dim    = out_dim;
    ctx->nf4        = 1;

    ctx->buf_gate = (float *)malloc((size_t)out_dim * sizeof(float));
    ctx->buf_up   = (float *)malloc((size_t)out_dim * sizeof(float));
    ctx->buf_x    = (float *)malloc((size_t)out_dim * sizeof(float));

    if (!ctx->buf_gate || !ctx->buf_up || !ctx->buf_x) {
        wubumm_h3norm_close(ctx);
        return NULL;
    }
    return ctx;
}

void wubumm_h3norm_apply(const wubumm_h3norm_t *ctx,
                         const float *x, float *out)
{
    if (!ctx || !x || !out) return;
    long in_dim  = ctx->in_dim;
    long out_dim = ctx->out_dim;

    if (ctx->nf4) {
        long row_bytes = wubumm_nf4_row_bytes(in_dim);
        float *wk = (float *)malloc((size_t)in_dim * sizeof(float));
        if (!wk) return;

        for (long o = 0; o < out_dim; o++) {
            const unsigned char *grow = ctx->gate_raw + (size_t)o * row_bytes;
            wubumm_nf4_dequantize_row(grow, wk, ctx->gate_scale, in_dim);
            float g = 0.0f;
            for (long i = 0; i < in_dim; i++) g += wk[i] * x[i];
            if (ctx->gate_b) g += ctx->gate_b[o];
            ctx->buf_x[o] = g;

            const unsigned char *urow = ctx->up_raw + (size_t)o * row_bytes;
            wubumm_nf4_dequantize_row(urow, wk, ctx->up_scale, in_dim);
            float u = 0.0f;
            for (long i = 0; i < in_dim; i++) u += wk[i] * x[i];
            if (ctx->up_b) u += ctx->up_b[o];
            ctx->buf_gate[o] = g;
            ctx->buf_up[o]   = u;
        }
        free(wk);
    } else {
        for (long o = 0; o < out_dim; o++) {
            float g = 0.0f, u = 0.0f;
            const float *gw = ctx->gate_w + (size_t)o * in_dim;
            const float *uw = ctx->up_w   + (size_t)o * in_dim;
            for (long i = 0; i < in_dim; i++) {
                float xi = x[i];
                g += gw[i] * xi;
                u += uw[i] * xi;
            }
            if (ctx->gate_b) g += ctx->gate_b[o];
            if (ctx->up_b)   u += ctx->up_b[o];
            ctx->buf_gate[o] = g;
            ctx->buf_up[o]   = u;
        }
    }

    /* H3 activation: gate = SiLU(g), up = tanh(u), out = gate * up */
    for (long o = 0; o < out_dim; o++) {
        float g = ctx->buf_gate[o];
        float u = ctx->buf_up[o];
        float sig = 1.0f / (1.0f + expf(-g));
        float silu = g * sig;
        float tanh_u = tanhf(u);   /* FIXED: was tanf() in wubuwizard */
        out[o] = silu * tanh_u;
    }
}

void wubumm_h3norm_close(wubumm_h3norm_t *ctx)
{
    if (!ctx) return;
    free(ctx->buf_gate);
    free(ctx->buf_up);
    free(ctx->buf_x);
    free(ctx);
}
