/* cross.h -- MultiHeadCrossAttention (text conditioning) for Sana-Video 2.0.
 *
 * Mirrors diffusion/model/nets/sana_blocks.py:48-113, non-xformers path:
 *   q      = q_linear(x);  k,v = kv_linear(cond).view(-1,2,C).unbind(2)
 *   q,k    = RMSNorm over C (eps 1e-6, norm_dim=-1) * weight
 *   heads  = d_model / num_heads, scale = 1/sqrt(head_dim)  (F.scaled_dot_product_attention default)
 *   out    = proj( softmax(q k^T * scale) v )
 * No mask is used on this path. Softmax and accumulation are done in double.
 */
#ifndef WUBU_SANA_CROSS_H
#define WUBU_SANA_CROSS_H

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "nn_ops.h"

#define CROSS_RMS_EPS 1e-6f

typedef struct {
    const float *w_q, *b_q, *w_kv, *b_kv, *w_proj, *b_proj, *w_qn, *w_kn;
    size_t T, S, C, H, D;          /* T query tokens, S conditioning tokens */
} cross_params;

typedef struct {
    float *q, *k, *v, *scores, *probs, *ctx, *out;
} cross_stages;

static void cross_free(cross_stages *st)
{
    free(st->q);      st->q = NULL;
    free(st->k);      st->k = NULL;
    free(st->v);      st->v = NULL;
    free(st->scores); st->scores = NULL;
    free(st->probs);  st->probs = NULL;
    free(st->ctx);    st->ctx = NULL;
    free(st->out);    st->out = NULL;
}

static int cross_forward(const float *x, const float *cond, const cross_params *p, cross_stages *st)
{
    const size_t T = p->T, S = p->S, C = p->C, H = p->H, D = p->D;
    memset(st, 0, sizeof *st);
    st->q      = (float *)calloc(T * C, sizeof(float));
    st->k      = (float *)calloc(S * C, sizeof(float));
    st->v      = (float *)calloc(S * C, sizeof(float));
    st->scores = (float *)calloc(H * T * S, sizeof(float));
    st->probs  = (float *)calloc(H * T * S, sizeof(float));
    st->ctx    = (float *)calloc(T * C, sizeof(float));
    st->out    = (float *)calloc(T * C, sizeof(float));
    float *kv  = (float *)calloc(S * 2 * C, sizeof(float));
    float *qn  = (float *)calloc(T * C, sizeof(float));
    float *kn  = (float *)calloc(S * C, sizeof(float));
    if (!st->q || !st->k || !st->v || !st->scores || !st->probs || !st->ctx || !st->out ||
        !kv || !qn || !kn) {
        free(kv); free(qn); free(kn);
        cross_free(st);
        return -1;
    }

    linear(x, T, C, p->w_q, p->b_q, C, st->q);
    linear(cond, S, C, p->w_kv, p->b_kv, 2 * C, kv);
    for (size_t s = 0; s < S; ++s) {
        for (size_t c = 0; c < C; ++c) {
            st->k[s * C + c] = kv[s * 2 * C + c];
            st->v[s * C + c] = kv[s * 2 * C + C + c];
        }
    }

    for (size_t t = 0; t < T; ++t) rms_row(st->q + t * C, p->w_qn, C, CROSS_RMS_EPS, qn + t * C);
    for (size_t s = 0; s < S; ++s) rms_row(st->k + s * C, p->w_kn, C, CROSS_RMS_EPS, kn + s * C);

    const double scale = 1.0 / sqrt((double)D);
    for (size_t h = 0; h < H; ++h) {
        const size_t off = h * D;
        for (size_t t = 0; t < T; ++t) {
            const float *qrow = qn + t * C + off;
            double maxv = -INFINITY;
            for (size_t s = 0; s < S; ++s) {
                const float *krow = kn + s * C + off;
                double acc = 0.0;
                for (size_t d = 0; d < D; ++d) acc += (double)qrow[d] * (double)krow[d];
                acc *= scale;
                st->scores[(h * T + t) * S + s] = (float)acc;
                if (acc > maxv) maxv = acc;
            }
            double sum = 0.0;
            for (size_t s = 0; s < S; ++s) {
                double e = exp((double)st->scores[(h * T + t) * S + s] - maxv);
                st->probs[(h * T + t) * S + s] = (float)e;
                sum += e;
            }
            double inv = 1.0 / sum;
            for (size_t s = 0; s < S; ++s) {
                st->probs[(h * T + t) * S + s] = (float)((double)st->probs[(h * T + t) * S + s] * inv);
            }
            for (size_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (size_t s = 0; s < S; ++s) {
                    acc += (double)st->probs[(h * T + t) * S + s] * (double)st->v[s * C + off + d];
                }
                st->ctx[t * C + off + d] = (float)acc;
            }
        }
    }

    linear(st->ctx, T, C, p->w_proj, p->b_proj, C, st->out);

    free(kv); free(qn); free(kn);
    return 0;
}

#endif /* WUBU_SANA_CROSS_H */
