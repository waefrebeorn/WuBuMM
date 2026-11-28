/*
 * wubumm_h3_audio_enc.c - WuBuMM engine: H3 audio VAE encoder trunk (DAC).
 * See wubumm_h3_audio_enc.h for the layout. C11, no dependencies beyond libm.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "wubumm_h3_audio_enc.h"
#include "wubumm_h3_conv.h"
#include "wubumm_h3_snake.h"

/* ceil(stride / 2), as the reference pads the strided convolution. */
static int pad_stride(int stride) { return (stride + 1) / 2; }

void h3_enc_resunit_forward(const h3_enc_resunit_t *ru, const float *x, float *y,
                            float *scratch, int ch, int T, int dilation) {
    /* block: Snake1d -> conv(k=7, dilation, pad=(7-1)*d/2) -> Snake1d -> conv(k=1) */
    float *a = scratch;              /* Snakes + first conv output */
    float *b = scratch + (size_t)ch * T;

    h3_snake_forward(x, a, ru->a1, ch, T);

    int t1 = 0;
    h3_conv1d_weight_norm_forward(a, ru->v1, ru->g1, ru->b1, b,
                                  ch, ch, 7, 1, ((7 - 1) * dilation) / 2, 1, T, dilation);
    /* out length for even-dilation kernels can be T or T+1 in theory; the reference relies on
     * pad=(k-1)*d/2 keeping it exactly T for k=7. Guard rather than trust. */
    {
        int keff = dilation * (7 - 1) + 1;
        t1 = (T + 2 * (((7 - 1) * dilation) / 2) - keff) / 1 + 1;
    }

    h3_snake_forward(b, a, ru->a2, ch, t1);

    h3_conv1d_weight_norm_forward(a, ru->v2, ru->g2, ru->b2, y, ch, ch, 1, 1, 0, 1, t1, 1);

    /* shortcut, centre-cropped when the dilated conv shortened the axis */
    int pad = (T - t1) / 2;
    if (pad <= 0) {
        for (size_t i = 0; i < (size_t)ch * T; i++) y[i] += x[i];
    } else {
        for (int c = 0; c < ch; c++) {
            const float *src = x + (size_t)c * T + pad;
            float *dst = y + (size_t)c * t1;
            for (int t = 0; t < t1; t++) dst[t] += src[t];
        }
    }
}

size_t h3_enc_block_scratch(const h3_enc_block_t *blk, int T) {
    /* Layout: cur (ch*T), nxt (ch*T), then ru_scratch (2*ch*T for the residual unit's own two
     * buffers). The first version reserved only 3*ch*T in total and then handed the unit a
     * pointer 2*ch*T in, so every unit wrote ch*T floats past the end - an 8 MB overrun on the
     * first block that segfaulted before any number was printed. */
    size_t need = (size_t)blk->dim_in * (size_t)T * 2;      /* cur + nxt        */
    need += (size_t)blk->dim_in * (size_t)T * 2;            /* ru scratch       */
    need += (size_t)blk->dim_out * (size_t)(T / (blk->stride > 0 ? blk->stride : 1) + 2);
    return need;
}

void h3_enc_block_forward(const h3_enc_block_t *blk, const float *x, float *y,
                          float *scratch, int T, int *T_out) {
    const int ch = blk->dim_in;
    float *cur = scratch;                                  /* ch*T */
    float *nxt = scratch + (size_t)ch * T;                 /* ch*T */
    float *ru_scratch = scratch + (size_t)ch * T * 2;      /* 2*ch*T for the unit */

    memcpy(cur, x, (size_t)ch * T * sizeof(float));

    /* 3 residual units at dilations 1, 3, 9 - sequential, each feeding the next */
    static const int dil[3] = {1, 3, 9};
    for (int r = 0; r < 3; r++) {
        h3_enc_resunit_forward(&blk->ru[r], cur, nxt, ru_scratch, ch, T, dil[r]);
        float *swap = cur; cur = nxt; nxt = swap;
    }

    /* Snake1d, then the strided channel-doubling convolution */
    h3_snake_forward(cur, nxt, blk->a_out, ch, T);

    int out_T = 0;
    h3_conv1d_weight_norm_forward(nxt, blk->v, blk->g, blk->b, y,
                                  ch, blk->dim_out, 2 * blk->stride, blk->stride,
                                  pad_stride(blk->stride), 1, T, 1);
    /* out length: (T + 2*pad - k) / stride + 1 */
    out_T = (T + 2 * pad_stride(blk->stride) - 2 * blk->stride) / blk->stride + 1;
    if (T_out) *T_out = out_T;
}

int h3_audio_encode_trunk(const h3_audio_encoder_t *enc, const float *wave, int T,
                          float **out, int *out_ch, int *out_frames) {
    if (!enc || !wave || T <= 0 || !out || !out_ch || !out_frames) return 1;

    /* 1 -> 64 */
    int ch = 64;
    int cur_T = T;
    float *cur = (float *)malloc((size_t)ch * T * sizeof(float));
    if (!cur) return 2;
    h3_conv1d_weight_norm_forward(wave, enc->conv0_v, enc->conv0_g, enc->conv0_b, cur,
                                  1, ch, 7, 1, 3, 1, T, 1);

    for (int s = 0; s < 5; s++) {
        const h3_enc_block_t *blk = &enc->blk[s];
        int out_T = 0;
        size_t sc = h3_enc_block_scratch(blk, cur_T);
        float *scratch = (float *)malloc(sc * sizeof(float));
        float *nxt = (float *)malloc((size_t)blk->dim_out * (size_t)(cur_T + 8) * sizeof(float));
        if (!scratch || !nxt) { free(scratch); free(nxt); free(cur); return 3; }

        h3_enc_block_forward(blk, cur, nxt, scratch, cur_T, &out_T);
        free(scratch);
        free(cur);
        cur = nxt;
        ch = blk->dim_out;
        cur_T = out_T;
    }

    /* Snake1d(2048) then conv 2048 -> 2048, k=3, pad=1 */
    float *sn = (float *)malloc((size_t)ch * cur_T * sizeof(float));
    float *fin = (float *)malloc((size_t)H3_ENC_TRUNK_CH * (size_t)cur_T * sizeof(float));
    if (!sn || !fin) { free(sn); free(fin); free(cur); return 4; }

    h3_snake_forward(cur, sn, enc->a_final, ch, cur_T);
    h3_conv1d_weight_norm_forward(sn, enc->v_final, enc->g_final, enc->b_final, fin,
                                  H3_ENC_TRUNK_CH, H3_ENC_TRUNK_CH, 3, 1, 1, 1, cur_T, 1);
    free(sn);
    free(cur);

    *out = fin;
    *out_ch = H3_ENC_TRUNK_CH;
    *out_frames = cur_T;
    return 0;
}

int h3_audio_encode(const h3_audio_encoder_t *enc, const h3_enc_pre_t *pre,
                    const float *const *channels, int n_ch, int T,
                    const float *lat_mean, const float *lat_std,
                    float **out, int *out_frames) {
    if (!enc || !pre || !channels || n_ch <= 0 || T <= 0 || !out || !out_frames) return 1;

    /* right-pad to a whole number of hops, exactly as the reference does before encoding */
    int padded = ((T + H3_ENC_HOP - 1) / H3_ENC_HOP) * H3_ENC_HOP;
    float *buf = (float *)calloc((size_t)padded, sizeof(float));
    if (!buf) return 2;

    int frames = 0;
    float *lat = NULL;
    for (int ch = 0; ch < n_ch; ch++) {
        memset(buf, 0, (size_t)padded * sizeof(float));
        memcpy(buf, channels[ch], (size_t)T * sizeof(float));

        float *trunk = NULL;
        int tch = 0, tT = 0;
        int rc = h3_audio_encode_trunk(enc, buf, padded, &trunk, &tch, &tT);
        if (rc != 0) { free(buf); free(lat); return 3; }

        /* y and mean must not alias: the head reads y after writing it */
        float *y = (float *)malloc((size_t)32 * tT * sizeof(float));
        float *mean = (float *)malloc((size_t)32 * tT * sizeof(float));
        if (!y || !mean) { free(y); free(mean); free(trunk); free(buf); free(lat); return 4; }
        h3_enc_pre_block_forward(pre, trunk, y, mean, NULL, tT);
        free(y); free(trunk);

        if (!lat) {
            frames = tT;
            lat = (float *)malloc((size_t)32 * n_ch * tT * sizeof(float));
            if (!lat) { free(mean); free(buf); return 5; }
        }
        if (tT != frames) { free(mean); free(lat); free(buf); return 6; }

        for (int c = 0; c < 32; c++) {
            const float mu = lat_mean ? lat_mean[c] : 0.0f;
            const float sd = lat_std ? lat_std[c] : 1.0f;
            float *dst = lat + (size_t)(c * n_ch + ch) * frames;
            const float *src = mean + (size_t)c * frames;
            for (int t = 0; t < frames; t++) dst[t] = (src[t] - mu) / sd;
        }
        free(mean);
    }
    free(buf);
    *out = lat;
    *out_frames = frames;
    return 0;
}
