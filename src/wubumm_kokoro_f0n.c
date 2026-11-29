/*
 * wubumm_kokoro_f0n.c - WuBuMM engine: F0 (pitch) and N (energy) prediction, C11.
 *
 * Source of truth: kokoro/istftnet.py AdainResBlk1d + kokoro/modules.py ProsodyPredictor.F0Ntrain.
 *
 * Every conv here is weight-NORMALISED in the checkpoint (weight_v + weight_g), including the
 * depthwise ConvTranspose1d used for upsampling, so every kernel is rescaled by g/||v|| before use.
 *
 * Two traps this file gets right:
 *   1. AdainResBlk1d upsamples the residual path with depthwise ConvTranspose1d(k=3,s=2,pad=1,
 *      out_pad=1) but the SHORTCUT path with F.interpolate(scale_factor=2, mode='nearest'). Different
 *      operators; using one for both corrupts every block.
 *   2. AdaIN1d is InstanceNorm1d over time per channel and the checkpoint carries no instance-norm
 *      affine parameters (only each fc), so the norm is affine-identity and all modulation comes from
 *      (1+gamma)*norm(x)+beta.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubumm_kokoro.h"

/* debugging hook: dec.c sets this before the block it wants traced */
const char *kokoro_blk_tag = NULL;

static void dbgb(const char *tag, const float *v, int C, int T) {
    if (!kokoro_blk_tag || !getenv("KOKORO_BLK_DEBUG")) return;
    char path[512];
    snprintf(path, sizeof(path), "%s/c_%s.bin", getenv("KOKORO_DEBUG"), tag);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(&C, 4, 1, f); fwrite(&T, 4, 1, f);
    fwrite(v, sizeof(float), (size_t)C * T, f);
    fclose(f);
}

#define LEAKY 0.2f
#define IN_EPS 1e-5f

/* rescale a weight_norm pair into a plain kernel; norm is over all dims except out */
static void wn_rescale(const float *v, const float *g, int O, int per, float *w) {
    for (int o = 0; o < O; o++) {
        const float *vo = v + (size_t)o * per;
        float *wo = w + (size_t)o * per;
        double sq = 0.0;
        for (int i = 0; i < per; i++) sq += (double)vo[i] * vo[i];
        const float inv = (sq > 0.0) ? (float)(1.0 / sqrt(sq)) : 0.0f;
        const float gg = g[o];
        for (int i = 0; i < per; i++) wo[i] = vo[i] * inv * gg;
    }
}

/* x [C,T] -> out [O,T], stride 1 */
static void conv1d(const float *x, int C, int T, const float *w, const float *b,
                   int O, int K, int pad, float *out) {
    for (int o = 0; o < O; o++) {
        float *yo = out + (size_t)o * T;
        const float bv = b ? b[o] : 0.0f;
        for (int t = 0; t < T; t++) yo[t] = bv;
        for (int i = 0; i < C; i++) {
            const float *wr = w + ((size_t)o * C + i) * K;
            const float *xi = x + (size_t)i * T;
            for (int k = 0; k < K; k++) {
                const float wv = wr[k];
                if (wv == 0.0f) continue;
                const int shift = k - pad;
                const int t0 = (-shift > 0) ? -shift : 0;
                const int t1 = (T - shift < T) ? (T - shift) : T;
                for (int t = t0; t < t1; t++) yo[t] += wv * xi[t + shift];
            }
        }
    }
}

/* depthwise ConvTranspose1d k=3 s=2 pad=1 out_pad=1: x [C,T] -> out [C,2T] */
static void convt_dw(const float *x, int C, int T, const float *w /* [C,1,3] */,
                     const float *b, float *out) {
    const int T2 = 2 * T;
    for (int c = 0; c < C; c++) {
        float *yc = out + (size_t)c * T2;
        const float bv = b ? b[c] : 0.0f;
        for (int j = 0; j < T2; j++) yc[j] = bv;
        const float *wc = w + (size_t)c * 3;
        const float *xc = x + (size_t)c * T;
        for (int t = 0; t < T; t++) {
            const float xv = xc[t];
            for (int k = 0; k < 3; k++) {
                const int j = 2 * t - 1 + k;
                if (j >= 0 && j < T2) yc[j] += xv * wc[k];
            }
        }
    }
}

/* InstanceNorm1d(affine identity) over the time axis, biased variance */
static void inst_norm(float *x, int C, int T) {
    for (int c = 0; c < C; c++) {
        float *xc = x + (size_t)c * T;
        double mean = 0.0;
        for (int t = 0; t < T; t++) mean += xc[t];
        mean /= (double)T;
        double var = 0.0;
        for (int t = 0; t < T; t++) { const double d = xc[t] - mean; var += d * d; }
        var /= (double)T;
        const float inv = (float)(1.0 / sqrt(var + IN_EPS));
        for (int t = 0; t < T; t++) xc[t] = (float)((xc[t] - mean) * inv);
    }
}

/* AdaIN: gamma|beta from fc(style); x = (1+gamma)*InstanceNorm(x) + beta */
static void adain(float *x, int C, int T, const float *style, int S,
                  const float *fc_w, const float *fc_b, float *gb) {
    for (int r = 0; r < 2 * C; r++) {
        const float *wr = fc_w + (size_t)r * S;
        float acc = fc_b ? fc_b[r] : 0.0f;
        for (int k = 0; k < S; k++) acc += wr[k] * style[k];
        gb[r] = acc;
    }
    inst_norm(x, C, T);
    for (int c = 0; c < C; c++) {
        const float g = 1.0f + gb[c], bb = gb[C + c];
        float *xc = x + (size_t)c * T;
        for (int t = 0; t < T; t++) xc[t] = g * xc[t] + bb;
    }
}

static void leaky(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) if (x[i] < 0.0f) x[i] *= LEAKY;
}

static void up_nearest(const float *x, int C, int T, float *out) {
    for (int c = 0; c < C; c++) {
        const float *xc = x + (size_t)c * T;
        float *yc = out + (size_t)c * 2 * T;
        for (int t = 0; t < T; t++) { yc[2 * t] = xc[t]; yc[2 * t + 1] = xc[t]; }
    }
}

int kokoro_adain_scratch(int ci, int co, int T, int upsample) {
    const int Tu = upsample ? 2 * T : T;
    const int m = ci > co ? ci : co;
    /* wbuf holds max(conv1, conv2) kernel = co*m*3, then res/tmp/sc at m*Tu, then gamma|beta */
    return (int)((size_t)co * m * 3 + 3 * (size_t)m * Tu + 2 * (size_t)m + 16);
}

void kokoro_adain_block(const kokoro_adain_blk_t *b, const float *xin, int T,
                        const float *style, float *xout, float *scratch) {
    const int Ci = b->c_in, Co = b->c_out;
    const int Tu = b->upsample ? 2 * T : T;

    /* The kernel buffer must hold the LARGEST of conv1 (Co*Ci*3) and conv2 (Co*Co*3). Sizing it by
     * Co*Ci*3 alone overflows whenever Co > Ci - which is exactly the encode block (514 -> 1024), so
     * conv2's weight_norm rescale was trampling the residual buffer. */
    const size_t wsize = (size_t)Co * (Ci > Co ? Ci : Co) * 3;
    float *wbuf = scratch;
    float *res = wbuf + wsize;
    float *tmp = res + (size_t)(Ci > Co ? Ci : Co) * Tu;
    float *sc = tmp + (size_t)(Ci > Co ? Ci : Co) * Tu;
    float *gb = sc + (size_t)(Ci > Co ? Ci : Co) * Tu;

    /* ---- residual ---- */
    memcpy(res, xin, (size_t)Ci * T * sizeof(float));
    adain(res, Ci, T, style, KOKORO_STYLE_DIM, b->n1_fc_w, b->n1_fc_b, gb);
    leaky(res, (size_t)Ci * T);
    dbgb("blk_adain1", res, Ci, T);
    if (b->upsample) {
        wn_rescale(b->pool_v, b->pool_g, Ci, 3, wbuf);
        convt_dw(res, Ci, T, wbuf, b->pool_b, tmp);
        memcpy(res, tmp, (size_t)Ci * Tu * sizeof(float));
    }
    wn_rescale(b->w1_v, b->w1_g, Co, Ci * 3, wbuf);
    conv1d(res, Ci, Tu, wbuf, b->b1, Co, 3, 1, tmp);
    dbgb("blk_conv1", tmp, Co, Tu);
    memcpy(res, tmp, (size_t)Co * Tu * sizeof(float));

    adain(res, Co, Tu, style, KOKORO_STYLE_DIM, b->n2_fc_w, b->n2_fc_b, gb);
    leaky(res, (size_t)Co * Tu);
    wn_rescale(b->w2_v, b->w2_g, Co, Co * 3, wbuf);
    conv1d(res, Co, Tu, wbuf, b->b2, Co, 3, 1, tmp);
    memcpy(res, tmp, (size_t)Co * Tu * sizeof(float));

    /* ---- shortcut: nearest x2, then optional 1x1 ---- */
    if (b->upsample) up_nearest(xin, Ci, T, sc);
    else memcpy(sc, xin, (size_t)Ci * Tu * sizeof(float));

    if (Ci != Co) {
        for (int o = 0; o < Co; o++) {
            const float *vo = b->wsc_v + (size_t)o * Ci;
            double sq = 0.0;
            for (int i = 0; i < Ci; i++) sq += (double)vo[i] * vo[i];
            const float inv = (sq > 0.0) ? (float)(1.0 / sqrt(sq)) : 0.0f;
            float *yo = tmp + (size_t)o * Tu;
            for (int t = 0; t < Tu; t++) yo[t] = 0.0f;
            for (int i = 0; i < Ci; i++) {
                const float wv = vo[i] * inv * b->wsc_g[o];
                const float *xi = sc + (size_t)i * Tu;
                for (int t = 0; t < Tu; t++) yo[t] += wv * xi[t];
            }
        }
        memcpy(sc, tmp, (size_t)Co * Tu * sizeof(float));
    }

    dbgb("blk_short", sc, Co, Tu);
    dbgb("blk_res", res, Co, Tu);
    const float rs = 0.70710678118654752f;   /* 1/sqrt(2) */
    for (size_t i = 0; i < (size_t)Co * Tu; i++) xout[i] = (res[i] + sc[i]) * rs;
}

/* One F0 or N head: shared BiLSTM over frames, 3 AdaIN blocks, then a 1x1 conv to 1 channel. */
void kokoro_f0n_head(const kokoro_f0n_head_t *h, const float *en /* [F,640] */, int F,
                     const float *style, float *out /* [Fout] */, float *scratch) {
    const int H = KOKORO_DEN / 2;
    float *lst = scratch;                          /* [F,512]  */
    float *cur = lst + (size_t)F * KOKORO_DEN;     /* [512,2F] */
    float *nxt = cur + (size_t)F * 2 * KOKORO_DEN; /* [512,2F] */
    float *lscr = nxt + (size_t)F * 2 * KOKORO_DEN;/* bilstm scratch */
    float *blk_scr = lscr + 6 * H + (size_t)F * H;

    kokoro_bilstm(en, F, KOKORO_DEN + KOKORO_STYLE_DIM, H,
                  h->lstm.w_ih, h->lstm.w_hh, h->lstm.b_ih, h->lstm.b_hh,
                  h->lstm.w_ih_r, h->lstm.w_hh_r, h->lstm.b_ih_r, h->lstm.b_hh_r,
                  lst, lscr);

    /* the blocks are conv-shaped [C,T], while the LSTM output is [T,C] */
    int C = KOKORO_DEN, T = F;
    for (int t = 0; t < T; t++)
        for (int c = 0; c < C; c++) cur[(size_t)c * T + t] = lst[(size_t)t * C + c];

    for (int k = 0; k < h->nblk; k++) {
        kokoro_adain_block(&h->blocks[k], cur, T, style, nxt, blk_scr);
        C = h->blocks[k].c_out;
        T = h->blocks[k].upsample ? 2 * T : T;
        float *sw = cur; cur = nxt; nxt = sw;
    }
    /* 1x1 conv to a single channel */
    for (int t = 0; t < T; t++) {
        float acc = h->proj_b ? h->proj_b[0] : 0.0f;
        for (int c = 0; c < C; c++) acc += h->proj_w[c] * cur[(size_t)c * T + t];
        out[t] = acc;
    }
}

int kokoro_f0n_scratch(int F) {
    /* lst [F,512] + cur/nxt [512,2F] each + bilstm(6H + F*H) + block scratch
     * (kernel 512*512*3, res/tmp/sc at 512*2F each, gamma|beta) */
    const int H = KOKORO_DEN / 2;
    const size_t fixed = (size_t)F * KOKORO_DEN + 2 * (size_t)F * 2 * KOKORO_DEN
                       + 6 * H + (size_t)F * H + 1024 + 2048;
    const size_t blk = (size_t)512 * 512 * 3 + 3 * (size_t)512 * 2 * F;
    return (int)(fixed + blk);
}
