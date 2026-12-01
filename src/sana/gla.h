/* gla.h -- GatedLinearAttention forward for Sana-Video 2.0, as a reusable stage-recording unit.
 *
 * Canonical implementation. Mirrors diffusion/model/nets/sana_video2_blocks.py:65-125 exactly:
 *   q,k,v    = qkv(x) (bias=False) -> RMSNorm over C -> (heads, dim, T)
 *   qr,kr    = complex RoPE in double (table may be broadcast over heads)
 *   k_gated  = kr * sigmoid(beta_proj(x))
 *   key_value= v @ k_gated^T  (dim x dim, NO softmax denominator)
 *   out      = key_value @ qr -> RMSNorm over dim (norm_dim=-2, weight along dim)
 *   result   = proj( flatten(out) * sigmoid(output_gate(x)) )
 *
 * Every intermediate is retained so a gate can localise a mismatch to one line instead of guessing.
 */
#ifndef WUBU_SANA_GLA_H
#define WUBU_SANA_GLA_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nn_ops.h"

#define GLA_RMS_EPS 1e-5f

typedef struct {
    size_t T, C, H, D, R, rope_heads;
} gla_shape;

typedef struct {
    const float  *w_qkv, *w_qn, *w_kn, *w_beta, *b_beta;
    const float  *w_og, *b_og, *w_on, *w_proj, *b_proj;
    const double *rope;
    gla_shape     s;
} gla_params;

typedef struct {
    float *qn, *kn, *v, *qr, *kr, *beta, *kg, *kv, *pre, *post, *gated, *out;
} gla_stages;

static void gla_free(gla_stages *st)
{
    /* Explicit frees rather than casting the struct to an array of pointers: that cast relies on
     * layout with no padding, which is not guaranteed for a struct. */
    free(st->qn);    st->qn = NULL;
    free(st->kn);    st->kn = NULL;
    free(st->v);     st->v = NULL;
    free(st->qr);    st->qr = NULL;
    free(st->kr);    st->kr = NULL;
    free(st->beta);  st->beta = NULL;
    free(st->kg);    st->kg = NULL;
    free(st->kv);    st->kv = NULL;
    free(st->pre);   st->pre = NULL;
    free(st->post);  st->post = NULL;
    free(st->gated); st->gated = NULL;
    free(st->out);   st->out = NULL;
}

static int gla_forward(const float *in, const gla_params *p, gla_stages *st)
{
    const size_t T = p->s.T, C = p->s.C, H = p->s.H, D = p->s.D, R = p->s.R;
    const size_t rh_max = p->s.rope_heads;

    memset(st, 0, sizeof *st);
    float *qkv = (float *)malloc(T * 3 * C * sizeof(float));
    float *q   = (float *)malloc(T * C * sizeof(float));
    float *k   = (float *)malloc(T * C * sizeof(float));
    float *bpre = (float *)malloc(T * H * sizeof(float));
    float *og   = (float *)malloc(T * C * sizeof(float));
    st->qn    = (float *)calloc(C * T, sizeof(float));
    st->kn    = (float *)calloc(C * T, sizeof(float));
    st->v     = (float *)calloc(C * T, sizeof(float));
    st->qr    = (float *)calloc(C * T, sizeof(float));
    st->kr    = (float *)calloc(C * T, sizeof(float));
    st->beta  = (float *)calloc(H * T, sizeof(float));
    st->kg    = (float *)calloc(C * T, sizeof(float));
    st->kv    = (float *)calloc(H * D * D, sizeof(float));
    st->pre   = (float *)calloc(H * D * T, sizeof(float));
    st->post  = (float *)calloc(H * D * T, sizeof(float));
    st->gated = (float *)calloc(T * C, sizeof(float));
    st->out   = (float *)calloc(T * C, sizeof(float));
    if (!qkv || !q || !k || !bpre || !og || !st->qn || !st->kn || !st->v || !st->qr || !st->kr ||
        !st->beta || !st->kg || !st->kv || !st->pre || !st->post || !st->gated || !st->out) {
        free(qkv); free(q); free(k); free(bpre); free(og);
        gla_free(st);
        return -1;
    }

    /* 1) qkv projection, no bias; q/k/v split. */
    linear(in, T, C, p->w_qkv, NULL, 3 * C, qkv);
    for (size_t t = 0; t < T; ++t) {
        for (size_t c = 0; c < C; ++c) {
            q[t * C + c] = qkv[t * 3 * C + c];
            k[t * C + c] = qkv[t * 3 * C + C + c];
        }
    }

    /* 2) RMSNorm over C, scatter (t,c) -> (h,d,t). */
    float *tmp = (float *)malloc(C * sizeof(float));
    if (!tmp) { free(qkv); free(q); free(k); free(bpre); free(og); gla_free(st); return -1; }
    for (size_t t = 0; t < T; ++t) {
        const float *vrow = qkv + t * 3 * C + 2 * C;
        rms_row(q + t * C, p->w_qn, C, GLA_RMS_EPS, tmp);
        for (size_t c = 0; c < C; ++c) st->qn[(c / D * D + c % D) * T + t] = tmp[c];
        rms_row(k + t * C, p->w_kn, C, GLA_RMS_EPS, tmp);
        for (size_t c = 0; c < C; ++c) st->kn[(c / D * D + c % D) * T + t] = tmp[c];
        for (size_t c = 0; c < C; ++c) st->v[(c / D * D + c % D) * T + t] = vrow[c];
    }
    free(tmp);

    /* 3) complex RoPE in double; table broadcast over heads when rope_heads == 1. */
    for (size_t h = 0; h < H; ++h) {
        const size_t rh = (rh_max == 1) ? 0 : h;
        for (size_t t = 0; t < T; ++t) {
            for (size_t j = 0; j < R; ++j) {
                size_t i0 = (h * D + 2 * j) * T + t;
                size_t i1 = i0 + T;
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

    /* 4) per-(head,token) sigmoid beta gate. */
    linear(in, T, C, p->w_beta, p->b_beta, H, bpre);
    for (size_t t = 0; t < T; ++t) {
        for (size_t h = 0; h < H; ++h) st->beta[h * T + t] = (float)sigmoid_d((double)bpre[t * H + h]);
    }
    for (size_t h = 0; h < H; ++h) {
        for (size_t i = 0; i < D * T; ++i) {
            size_t idx = h * D * T + i;
            st->kg[idx] = (float)((double)st->kr[idx] * (double)st->beta[h * T + (i % T)]);
        }
    }

    /* 5) key_value = v @ k_gated^T  (dim x dim state). */
    for (size_t h = 0; h < H; ++h) {
        for (size_t d1 = 0; d1 < D; ++d1) {
            for (size_t d2 = 0; d2 < D; ++d2) {
                double acc = 0.0;
                for (size_t t = 0; t < T; ++t) {
                    acc += (double)st->v[(h * D + d1) * T + t] * (double)st->kg[(h * D + d2) * T + t];
                }
                st->kv[(h * D + d1) * D + d2] = (float)acc;
            }
        }
    }

    /* 6) pre = key_value @ q_rope, RMSNorm over dim (norm_dim=-2 => weight along dim). */
    for (size_t h = 0; h < H; ++h) {
        for (size_t d = 0; d < D; ++d) {
            for (size_t t = 0; t < T; ++t) {
                double acc = 0.0;
                for (size_t d2 = 0; d2 < D; ++d2) {
                    acc += (double)st->kv[(h * D + d) * D + d2] * (double)st->qr[(h * D + d2) * T + t];
                }
                st->pre[(h * D + d) * T + t] = (float)acc;
            }
        }
    }
    for (size_t h = 0; h < H; ++h) {
        for (size_t t = 0; t < T; ++t) {
            double ss = 0.0;
            for (size_t d = 0; d < D; ++d) {
                double val = st->pre[(h * D + d) * T + t];
                ss += val * val;
            }
            double inv = 1.0 / sqrt(ss / (double)D + (double)GLA_RMS_EPS);
            for (size_t d = 0; d < D; ++d) {
                size_t idx = (h * D + d) * T + t;
                st->post[idx] = (float)((double)st->pre[idx] * inv * (double)p->w_on[d]);
            }
        }
    }

    /* 7) flatten with c = h*D + d, output gate, projection. */
    for (size_t h = 0; h < H; ++h) {
        for (size_t d = 0; d < D; ++d) {
            for (size_t t = 0; t < T; ++t) {
                st->gated[t * C + h * D + d] = st->post[(h * D + d) * T + t];
            }
        }
    }
    linear(in, T, C, p->w_og, p->b_og, C, og);
    for (size_t i = 0; i < T * C; ++i) {
        st->gated[i] = (float)((double)st->gated[i] * sigmoid_d((double)og[i]));
    }
    linear(st->gated, T, C, p->w_proj, p->b_proj, C, st->out);

    free(qkv); free(q); free(k); free(bpre); free(og);
    return 0;
}

#endif /* WUBU_SANA_GLA_H */
