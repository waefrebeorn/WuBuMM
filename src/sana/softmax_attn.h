/* softmax_attn.h -- GatedSoftmaxAttention for Sana-Video 2.0's dense-anchor layers.
 *
 * Mirrors diffusion/model/nets/sana_video2_blocks.py:128-181. These are 8 of the 32 layers (indices
 * 3,7,11,15,19,23,27,31 from get_softmax_layer_indices). They differ from the GLA layers in four ways
 * that all matter numerically:
 *   * 10 heads of 256 (dim // softmax_head_dim), not 20 of 128
 *   * their own RoPE table (rope_softmax, R = dim/2 = 128 pairs) -- not the linear layer's table
 *   * rope is applied token-first, so the tensor is (T, C) throughout with c = head*dim + d
 *   * full softmax over every token, scale = 1/sqrt(head_dim) = 1/16 for dim 256
 *
 * Softmax and accumulation run in double: the reference computes them in fp32, so agreeing to ~1e-7
 * here means we are at least as accurate, and any real difference still shows up.
 */
#ifndef WUBU_SANA_SOFTMAX_ATTN_H
#define WUBU_SANA_SOFTMAX_ATTN_H

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "nn_ops.h"

#define SM_RMS_EPS 1e-5f

typedef struct {
    const float  *w_qkv, *w_qn, *w_kn, *w_og, *b_og, *w_proj, *b_proj;
    const double *rope;
    size_t T, C, H, D, R, rope_heads;
} sm_params;

typedef struct {
    float *qn, *kn, *v, *qr, *kr, *scores, *probs, *ctx, *gate, *gated, *out;
} sm_stages;

static void sm_free(sm_stages *st)
{
    free(st->qn);     st->qn = NULL;
    free(st->kn);     st->kn = NULL;
    free(st->v);      st->v = NULL;
    free(st->qr);     st->qr = NULL;
    free(st->kr);     st->kr = NULL;
    free(st->scores); st->scores = NULL;
    free(st->probs);  st->probs = NULL;
    free(st->ctx);    st->ctx = NULL;
    free(st->gate);   st->gate = NULL;
    free(st->gated);  st->gated = NULL;
    free(st->out);    st->out = NULL;
}

static int sm_forward(const float *x, const sm_params *p, sm_stages *st)
{
    const size_t T = p->T, C = p->C, H = p->H, D = p->D, R = p->R;
    memset(st, 0, sizeof *st);
    st->qn     = (float *)calloc(T * C, sizeof(float));
    st->kn     = (float *)calloc(T * C, sizeof(float));
    st->v      = (float *)calloc(T * C, sizeof(float));
    st->qr     = (float *)calloc(T * C, sizeof(float));
    st->kr     = (float *)calloc(T * C, sizeof(float));
    st->scores = (float *)calloc(H * T * T, sizeof(float));
    st->probs  = (float *)calloc(H * T * T, sizeof(float));
    st->ctx    = (float *)calloc(T * C, sizeof(float));
    st->gate   = (float *)calloc(T * C, sizeof(float));
    st->gated  = (float *)calloc(T * C, sizeof(float));
    st->out    = (float *)calloc(T * C, sizeof(float));
    float *qkv = (float *)calloc(T * 3 * C, sizeof(float));
    float *og   = (float *)calloc(T * C, sizeof(float));
    float *row  = (float *)calloc(C, sizeof(float));
    if (!st->qn || !st->kn || !st->v || !st->qr || !st->kr || !st->scores || !st->probs ||
        !st->ctx || !st->gate || !st->gated || !st->out || !qkv || !og || !row) {
        free(qkv); free(og); free(row);
        sm_free(st);
        return -1;
    }

    /* 1) qkv projection (qkv_bias=False), then norm over C while still token-first. */
    linear(x, T, C, p->w_qkv, NULL, 3 * C, qkv);
    for (size_t t = 0; t < T; ++t) {
        const float *qp = qkv + t * 3 * C;
        const float *kp = qp + C;
        const float *vp = kp + C;
        rms_row(qp, p->w_qn, C, SM_RMS_EPS, row);
        memcpy(st->qn + t * C, row, C * sizeof(float));
        rms_row(kp, p->w_kn, C, SM_RMS_EPS, row);
        memcpy(st->kn + t * C, row, C * sizeof(float));
        memcpy(st->v + t * C, vp, C * sizeof(float));
    }
    free(row);

    /* 2) complex RoPE in double, pairs (d, d+1) inside each head; table may be broadcast over heads. */
    const size_t rh_max = p->rope_heads;
    for (size_t t = 0; t < T; ++t) {
        for (size_t h = 0; h < H; ++h) {
            const size_t rh = (rh_max == 1) ? 0 : h;
            for (size_t j = 0; j < R; ++j) {
                size_t i0 = t * C + h * D + 2 * j;
                size_t i1 = i0 + 1;
                size_t ri = ((rh * T + t) * R + j) * 2;
                double fre = p->rope[ri], fim = p->rope[ri + 1];
                double re = st->qn[i0], im = st->qn[i1];
                st->qr[i0] = (float)(re * fre - im * fim);
                st->qr[i1] = (float)(re * fim + im * fre);
                re = st->kn[i0]; im = st->kn[i1];
                st->kr[i0] = (float)(re * fre - im * fim);
                st->kr[i1] = (float)(re * fim + im * fre);
            }
        }
    }

    /* 3) full softmax attention per head. */
    const double scale = 1.0 / sqrt((double)D);
    for (size_t h = 0; h < H; ++h) {
        const size_t off = h * D;
        for (size_t t = 0; t < T; ++t) {
            const float *qrow = st->qr + t * C + off;
            double maxv = -INFINITY;
            for (size_t s = 0; s < T; ++s) {
                const float *krow = st->kr + s * C + off;
                double acc = 0.0;
                for (size_t d = 0; d < D; ++d) acc += (double)qrow[d] * (double)krow[d];
                acc *= scale;
                st->scores[(h * T + t) * T + s] = (float)acc;
                if (acc > maxv) maxv = acc;
            }
            double sum = 0.0;
            for (size_t s = 0; s < T; ++s) {
                double e = exp((double)st->scores[(h * T + t) * T + s] - maxv);
                st->probs[(h * T + t) * T + s] = (float)e;
                sum += e;
            }
            double inv = 1.0 / sum;
            for (size_t s = 0; s < T; ++s) {
                st->probs[(h * T + t) * T + s] = (float)((double)st->probs[(h * T + t) * T + s] * inv);
            }
            for (size_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (size_t s = 0; s < T; ++s) {
                    acc += (double)st->probs[(h * T + t) * T + s] * (double)st->v[s * C + off + d];
                }
                st->ctx[t * C + off + d] = (float)acc;
            }
        }
    }

    /* 4) sigmoid output gate on the module input (not on ctx), then projection. */
    linear(x, T, C, p->w_og, p->b_og, C, og);
    for (size_t i = 0; i < T * C; ++i) {
        st->gate[i] = (float)sigmoid_d((double)og[i]);
        st->gated[i] = (float)((double)st->ctx[i] * (double)st->gate[i]);
    }
    linear(st->gated, T, C, p->w_proj, p->b_proj, C, st->out);

    free(qkv); free(og);
    return 0;
}

#endif /* WUBU_SANA_SOFTMAX_ATTN_H */
