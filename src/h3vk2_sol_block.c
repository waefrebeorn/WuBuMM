/* h3vk2_sol_block.c — see h3vk2_sol_block.h.
 *
 * Follows SolH3Block._attention line for line on the padded (masked-SDPA) branch, which is the branch a
 * device without FlashAttention takes. Accumulation is double inside the primitives (line 5 of the
 * reference's own notes about fp32 BLAS), attention scores and softmax are double with the result stored
 * float32.
 */
#include "h3vk2_sol_block.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sana/nn_ops.h"

/* scaled dot-product attention for a batch of (nq, nk) problems, q/k/v in (rows, heads, dh) layout.
 * `valid` (nk) may be NULL; masked keys contribute nothing and a fully masked query yields zeros. */
static int attend_rows(const float *q, int nq, const float *k, const float *v, int nk,
                        const unsigned char *valid, int heads, int dh, float *out) {
    const double scale = 1.0 / sqrt((double)dh);
    double *scores = (double *)malloc(sizeof(double) * (size_t)nk);
    if (!scores) return -1;
    double dbg_maxp = 0.0;   /* softmax concentration: ~1/nk is healthy, ~1.0 means saturated */
    int dbg_any = 0;
    for (int hd = 0; hd < heads; hd++) {
        for (int i = 0; i < nq; i++) {
            const float *qrow = q + ((size_t)i * (size_t)heads + (size_t)hd) * (size_t)dh;
            double maxv = -INFINITY;
            int any = 0;
            for (int j = 0; j < nk; j++) {
                if (valid && !valid[j]) {
                    scores[j] = -INFINITY;
                    continue;
                }
                const float *krow = k + ((size_t)j * (size_t)heads + (size_t)hd) * (size_t)dh;
                double dot = 0.0;
                for (int d = 0; d < dh; d++) dot += (double)qrow[d] * (double)krow[d];
                const double s = dot * scale;
                scores[j] = s;
                if (s > maxv) maxv = s;
                any = 1;
            }
            float *orow = out + ((size_t)i * (size_t)heads + (size_t)hd) * (size_t)dh;
            if (!any) {
                memset(orow, 0, sizeof(float) * (size_t)dh);
                continue;
            }
            double den = 0.0;
            for (int j = 0; j < nk; j++) {
                if (scores[j] == -INFINITY) continue;
                scores[j] = exp(scores[j] - maxv);
                den += scores[j];
            }
            double *acc = (double *)calloc((size_t)dh, sizeof(double));
            if (!acc) {
                free(scores);
                return -1;
            }
            for (int j = 0; j < nk; j++) {
                if (scores[j] == -INFINITY) continue;
                const double p = scores[j] / den;
                if (p > dbg_maxp) dbg_maxp = p;
                const float *vrow = v + ((size_t)j * (size_t)heads + (size_t)hd) * (size_t)dh;
                for (int d = 0; d < dh; d++) acc[d] += p * (double)vrow[d];
            }
            for (int d = 0; d < dh; d++) orow[d] = (float)acc[d];
            free(acc);
        }
    }
    free(scores);
    if (getenv("SOL_ATTN_DEBUG")) {
        static long calls = 0;
        if (calls < 6) {
            calls++;
            int nvalid = 0;
            for (int j = 0; j < nk; j++) if (!valid || valid[j]) nvalid++;
            printf("[ATTN] nq=%4d nk=%5d valid=%5d maxp=%.4f  uniform=%.4f\n",
                   nq, nk, nvalid, dbg_maxp, nvalid > 0 ? 1.0 / nvalid : 0.0);
            fflush(stdout);
        }
    }
    return 0;
}

/* RMSNorm over dh for every (row, head) pair of a (rows, heads, dh) buffer, no affine (norm_q/norm_k). */
static void rms_heads(float *buf, int rows, int heads, int dh, float eps) {
    for (int r = 0; r < rows; r++) {
        for (int hd = 0; hd < heads; hd++) {
            float *p = buf + ((size_t)r * (size_t)heads + (size_t)hd) * (size_t)dh;
            double ss = 0.0;
            for (int d = 0; d < dh; d++) ss += (double)p[d] * (double)p[d];
            const float inv = (float)(1.0 / sqrt(ss / (double)dh + (double)eps));
            for (int d = 0; d < dh; d++) p[d] *= inv;
        }
    }
}

int h3vk2_sol_block_forward(const h3vk2_sol_cfg *c, const h3vk2_sol_w *w, const float *x, const float *g,
                            const h3vk2_sol_rope *rope, const h3vk2_sol_rows *rows, float *out_x,
                            float *out_g, h3vk2_sol_trace *tr) {
    if (!c || !w || !x || !g || !rope || !rows || !out_x || !out_g) return -1;
    if (c->dh != H3_SOL_HEAD_DIM || c->dim != c->heads * c->dh) return -1;
    const int B = rows->B, H = rows->H, W = rows->W, S = rows->S, nb = rows->nb;
    const int N = rows->N, Ng = B * nb * S, NR = N + Ng, dim = c->dim, heads = c->heads, dh = c->dh;
    const int ffn = c->ffn;

    float *n1 = (float *)malloc(sizeof(float) * (size_t)NR * (size_t)dim);
    float *qkv = (float *)malloc(sizeof(float) * (size_t)NR * (size_t)3 * (size_t)dim);
    float *qbuf = (float *)malloc(sizeof(float) * (size_t)NR * (size_t)heads * (size_t)dh);
    float *kbuf = (float *)malloc(sizeof(float) * (size_t)NR * (size_t)heads * (size_t)dh);
    float *vbuf = (float *)malloc(sizeof(float) * (size_t)NR * (size_t)heads * (size_t)dh);
    float *owin = (float *)malloc(sizeof(float) * (size_t)rows->nwin * (size_t)rows->L * (size_t)dim);
    float *otok = (float *)malloc(sizeof(float) * (size_t)N * (size_t)dim);
    float *og = (float *)malloc(sizeof(float) * (size_t)Ng * (size_t)dim);
    float *proj = (float *)malloc(sizeof(float) * (size_t)(N > Ng ? N : Ng) * (size_t)dim);
    float *n2 = (float *)malloc(sizeof(float) * (size_t)(N > Ng ? N : Ng) * (size_t)dim);
    float *h1 = (float *)malloc(sizeof(float) * (size_t)(N > Ng ? N : Ng) * (size_t)2 * (size_t)ffn);
    float *h2 = (float *)malloc(sizeof(float) * (size_t)(N > Ng ? N : Ng) * (size_t)ffn);
    float *ff = (float *)malloc(sizeof(float) * (size_t)(N > Ng ? N : Ng) * (size_t)dim);
    int rc = -1;
    if (!n1 || !qkv || !qbuf || !kbuf || !vbuf || !owin || !otok || !og || !proj || !n2 || !h1 || !h2 || !ff)
        goto done;

    /* the unified row space: tokens first, then globals — one norm and one qkv for both attentions */
    for (int r = 0; r < N; r++)
        memcpy(n1 + (size_t)r * dim, x + (size_t)r * dim, sizeof(float) * (size_t)dim);
    for (int r = 0; r < Ng; r++)
        memcpy(n1 + (size_t)(N + r) * dim, g + (size_t)r * dim, sizeof(float) * (size_t)dim);
    for (int r = 0; r < NR; r++) rms_row(n1 + (size_t)r * dim, w->norm1, (size_t)dim, c->eps,
                                         n1 + (size_t)r * dim);
    if (tr && tr->n1) memcpy(tr->n1, n1, sizeof(float) * (size_t)NR * (size_t)dim);

    linear(n1, (size_t)NR, (size_t)dim, w->qkv_w, w->qkv_b, (size_t)3 * (size_t)dim, qkv);
    if (tr && tr->qkv) memcpy(tr->qkv, qkv, sizeof(float) * (size_t)NR * (size_t)3 * (size_t)dim);

    /* qkv.view(-1, heads, 3, dh): head-major, then the q/k/v triple */
    for (int r = 0; r < NR; r++) {
        const float *row = qkv + (size_t)r * (size_t)3 * (size_t)dim;
        for (int hd = 0; hd < heads; hd++) {
            const size_t o = ((size_t)r * (size_t)heads + (size_t)hd) * (size_t)dh;
            memcpy(qbuf + o, row + ((size_t)hd * 3 + 0) * (size_t)dh, sizeof(float) * (size_t)dh);
            memcpy(kbuf + o, row + ((size_t)hd * 3 + 1) * (size_t)dh, sizeof(float) * (size_t)dh);
            memcpy(vbuf + o, row + ((size_t)hd * 3 + 2) * (size_t)dh, sizeof(float) * (size_t)dh);
        }
    }
    rms_heads(qbuf, NR, heads, dh, c->eps);
    rms_heads(kbuf, NR, heads, dh, c->eps);
    /* rope touches token rows only (q[:N], k[:N]); global rows are not rotated */
    for (int r = 0; r < N; r++) {
        const int tok = r % N;
        h3vk2_sol_rope_apply(rope, tok, heads, dh, qbuf + (size_t)r * (size_t)heads * (size_t)dh);
        h3vk2_sol_rope_apply(rope, tok, heads, dh, kbuf + (size_t)r * (size_t)heads * (size_t)dh);
    }
    if (tr && tr->q) memcpy(tr->q, qbuf, sizeof(float) * (size_t)N * (size_t)heads * (size_t)dh);

    /* global attention: S queries per (batch, native block) over that block's gathered rows plus its globals */
    {
        const size_t rowlen = (size_t)H3_SOL_BLOCK * (size_t)H * (size_t)W + (size_t)S;
        float *gk = (float *)malloc(sizeof(float) * rowlen * (size_t)heads * (size_t)dh);
        float *gv = (float *)malloc(sizeof(float) * rowlen * (size_t)heads * (size_t)dh);
        if (!gk || !gv) {
            free(gk);
            free(gv);
            goto done;
        }
        for (int b = 0; b < B && rc != 0; b++) {
            for (int blk = 0; blk < nb; blk++) {
                const int *gr = rows->glob_rows + ((size_t)b * (size_t)nb + (size_t)blk) * rowlen;
                const unsigned char *valid = rows->glob_valid + ((size_t)b * (size_t)nb + (size_t)blk) * rowlen;
                for (size_t j = 0; j < rowlen; j++) {
                    memcpy(gk + j * (size_t)heads * (size_t)dh, kbuf + (size_t)gr[j] * (size_t)heads * (size_t)dh,
                           sizeof(float) * (size_t)heads * (size_t)dh);
                    memcpy(gv + j * (size_t)heads * (size_t)dh, vbuf + (size_t)gr[j] * (size_t)heads * (size_t)dh,
                           sizeof(float) * (size_t)heads * (size_t)dh);
                }
                const int qrow0 = N + (b * nb + blk) * S;
                for (int i = 0; i < S; i++) {
                    if (attend_rows(qbuf + (size_t)(qrow0 + i) * (size_t)heads * (size_t)dh, 1, gk, gv,
                                    (int)rowlen, valid, heads, dh, og + (size_t)(qrow0 - N + i) * dim) != 0) {
                        free(gk);
                        free(gv);
                        goto done;
                    }
                }
            }
        }
        free(gk);
        free(gv);
    }
    if (tr && tr->og) memcpy(tr->og, og, sizeof(float) * (size_t)Ng * (size_t)dim);

    /* window attention: every padded slot is a query; the key mask removes padding and the second
     * global group when both latents of a window live in the same native block */
    {
        const int klen = rows->L + 2 * S;
        float *wk = (float *)malloc(sizeof(float) * (size_t)klen * (size_t)heads * (size_t)dh);
        float *wv = (float *)malloc(sizeof(float) * (size_t)klen * (size_t)heads * (size_t)dh);
        float *wq = (float *)malloc(sizeof(float) * (size_t)rows->L * (size_t)heads * (size_t)dh);
        if (!wk || !wv || !wq) {
            free(wk);
            free(wv);
            free(wq);
            goto done;
        }
        for (int win = 0; win < rows->nwin; win++) {
            const int *qr = rows->q_rows + (size_t)win * rows->L;
            const int *kr = rows->key_rows + (size_t)win * (size_t)klen;
            const unsigned char *kv = rows->key_valid + (size_t)win * (size_t)klen;
            for (int j = 0; j < rows->L; j++)
                memcpy(wq + (size_t)j * (size_t)heads * (size_t)dh, qbuf + (size_t)qr[j] * (size_t)heads * (size_t)dh,
                       sizeof(float) * (size_t)heads * (size_t)dh);
            for (int j = 0; j < klen; j++) {
                memcpy(wk + (size_t)j * (size_t)heads * (size_t)dh, kbuf + (size_t)kr[j] * (size_t)heads * (size_t)dh,
                       sizeof(float) * (size_t)heads * (size_t)dh);
                memcpy(wv + (size_t)j * (size_t)heads * (size_t)dh, vbuf + (size_t)kr[j] * (size_t)heads * (size_t)dh,
                       sizeof(float) * (size_t)heads * (size_t)dh);
            }
            if (attend_rows(wq, rows->L, wk, wv, klen, kv, heads, dh,
                            owin + (size_t)win * (size_t)rows->L * (size_t)dim) != 0) {
                free(wk);
                free(wv);
                free(wq);
                goto done;
            }
        }
        free(wk);
        free(wv);
        free(wq);
    }
    /* back to token order: o[output_rows] */
    for (int r = 0; r < N; r++) {
        const int slot = rows->output_rows[r];
        memcpy(otok + (size_t)r * dim, owin + (size_t)slot * dim, sizeof(float) * (size_t)dim);
    }
    if (tr && tr->o) memcpy(tr->o, otok, sizeof(float) * (size_t)N * (size_t)dim);

    /* attention residual: x + to_out(o) * scale1, and the same for the globals */
    linear(otok, (size_t)N, (size_t)dim, w->out_w, w->out_b, (size_t)dim, proj);
    for (int r = 0; r < N; r++)
        for (int i = 0; i < dim; i++)
            out_x[(size_t)r * dim + i] = x[(size_t)r * dim + i] + proj[(size_t)r * dim + i] * w->scale1[i];
    if (tr && tr->x_attn) memcpy(tr->x_attn, out_x, sizeof(float) * (size_t)N * (size_t)dim);

    linear(og, (size_t)Ng, (size_t)dim, w->out_w, w->out_b, (size_t)dim, proj);
    for (int r = 0; r < Ng; r++)
        for (int i = 0; i < dim; i++)
            out_g[(size_t)r * dim + i] = g[(size_t)r * dim + i] + proj[(size_t)r * dim + i] * w->scale1[i];

    /* FFN residual (shared weights, applied to tokens and globals separately) */
    for (int pass = 0; pass < 2; pass++) {
        const int rows_n = pass ? Ng : N;
        float *base = pass ? out_g : out_x;
        for (int r = 0; r < rows_n; r++) rms_row(base + (size_t)r * dim, w->norm2, (size_t)dim, c->eps,
                                                 n2 + (size_t)r * dim);
        linear(n2, (size_t)rows_n, (size_t)dim, w->w1, w->w1_b, (size_t)2 * (size_t)ffn, h1);
        for (int r = 0; r < rows_n; r++) {
            for (int i = 0; i < ffn; i++) {
                const double z = (double)h1[(size_t)r * (size_t)2 * ffn + i];
                const double up = (double)h1[(size_t)r * (size_t)2 * ffn + ffn + i];
                h2[(size_t)r * ffn + i] = (float)(silu_d(z) * up);
            }
        }
        linear(h2, (size_t)rows_n, (size_t)ffn, w->w2, w->w2_b, (size_t)dim, ff);
        for (int r = 0; r < rows_n; r++)
            for (int i = 0; i < dim; i++)
                base[(size_t)r * dim + i] += ff[(size_t)r * dim + i] * w->scale2[i];
    }

    rc = 0;
done:
    free(n1);
    free(qkv);
    free(qbuf);
    free(kbuf);
    free(vbuf);
    free(owin);
    free(otok);
    free(og);
    free(proj);
    free(n2);
    free(h1);
    free(h2);
    free(ff);
    return rc;
}
