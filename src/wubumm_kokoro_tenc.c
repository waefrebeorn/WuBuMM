/*
 * wubumm_kokoro_tenc.c - WuBuMM engine: Kokoro text encoder, C11.
 *
 * Topology taken from the shipped kokoro/modules.py:
 *   embedding(178,512) -> 3 x [ conv1d(512,512,k=5,pad=2,bias) ; LayerNorm(512,eps=1e-5) ;
 *                             LeakyReLU(0.2) ; dropout(0.2, eval no-op) ] -> BiLSTM(512 -> 256)
 *
 * Two details that are easy to get wrong and are load-bearing:
 *   1. the conv weight is weight-NORMALISED. The checkpoint stores weight_v and weight_g separately
 *      and the real kernel is  w = g * v / ||v||  with the norm taken over (in, k) per output
 *      channel. Reading weight_v directly gives a wrong kernel that still looks plausible.
 *   2. Kokoro's LayerNorm transposes first, so it normalises across the 512 channels of each token,
 *      not across time. Normalising over T instead produces garbage that only shows up at the LSTM.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "wubumm_kokoro.h"

#define TENC_K 5
#define TENC_PAD 2

/* Build the true conv kernel from weight_norm's g/v pair. w: [C, C, K] row-major. */
static void build_kernel(const float *v, const float *g, int C, float *w) {
    const int per = C * TENC_K;
    for (int o = 0; o < C; o++) {
        const float *vo = v + (size_t)o * per;
        float *wo = w + (size_t)o * per;
        double sq = 0.0;
        for (int i = 0; i < per; i++) sq += (double)vo[i] * vo[i];
        const float inv = (sq > 0.0) ? (float)(1.0 / sqrt(sq)) : 0.0f;
        const float gg = g[o];
        for (int i = 0; i < per; i++) wo[i] = vo[i] * inv * gg;
    }
}

void kokoro_text_encoder(const float *emb, const int *ids, int T,
                         const kokoro_conv_block_t *blk, int depth,
                         const kokoro_bilstm_t *lstm,
                         float *out, float *scratch) {
    const int C = KOKORO_TENC_CH;
    float *x = scratch;                       /* [T,C] current */
    float *y = x + (size_t)T * C;             /* [T,C] next    */
    float *w = y + (size_t)T * C;             /* [C*C*K] kernel */
    float *lstm_scr = w + (size_t)C * C * TENC_K;

    /* embedding lookup */
    for (int t = 0; t < T; t++) {
        const int id = ids[t];
        const float *e = emb + (size_t)id * C;
        memcpy(x + (size_t)t * C, e, (size_t)C * sizeof(float));
    }

    for (int d = 0; d < depth; d++) {
        const kokoro_conv_block_t *b = &blk[d];
        build_kernel(b->w_v, b->w_g, C, w);

        /* conv1d k=5 pad=2, bias, then transpose-LayerNorm, then LeakyReLU(0.2) */
        for (int t = 0; t < T; t++) {
            float *yt = y + (size_t)t * C;
            for (int o = 0; o < C; o++) yt[o] = b->bias[o];
            for (int k = 0; k < TENC_K; k++) {
                const int ts = t + k - TENC_PAD;
                if (ts < 0 || ts >= T) continue;      /* zero pad */
                const float *xt = x + (size_t)ts * C;
                for (int o = 0; o < C; o++) {
                    const float *wr = w + ((size_t)o * C) * TENC_K + k;
                    float acc = 0.0f;
                    for (int i = 0; i < C; i++) acc += wr[(size_t)i * TENC_K] * xt[i];
                    yt[o] += acc;
                }
            }
            /* LayerNorm over the channels of this token, affine */
            float mean = 0.0f, var = 0.0f;
            for (int i = 0; i < C; i++) mean += yt[i];
            mean /= (float)C;
            for (int i = 0; i < C; i++) { const float dd = yt[i] - mean; var += dd * dd; }
            var /= (float)C;
            const float inv = 1.0f / sqrtf(var + KOKORO_LN_EPS_ADALN);
            for (int i = 0; i < C; i++) {
                float nv = (yt[i] - mean) * inv * b->gamma[i] + b->beta[i];
                yt[i] = (nv > 0.0f) ? nv : 0.2f * nv;   /* LeakyReLU(0.2) */
            }
        }
        float *tmp = x; x = y; y = tmp;            /* swap */
    }

    /* BiLSTM 512 -> 256 x 2 = 512 */
    kokoro_bilstm(x, T, C, C / 2, lstm->w_ih, lstm->w_hh, lstm->b_ih, lstm->b_hh,
                  lstm->w_ih_r, lstm->w_hh_r, lstm->b_ih_r, lstm->b_hh_r, out, lstm_scr);
}

int kokoro_tenc_scratch(int T) {
    const int C = KOKORO_TENC_CH;
    return (int)((size_t)T * 2 * C + (size_t)C * C * TENC_K + 6 * (C / 2) + (size_t)T * (C / 2));
}

/*
 * Duration alignment. model.py builds pred_aln_trg by writing each token index `dur` times in order,
 * then gathers t_enc with it, so frame f takes token align[f]. The frame count is sum(durs) - for this
 * reference that is 103, which is the number the audio length check depends on.
 */
int kokoro_align(const float *tenc, const int *durs, int T, int C, float *out, int *align) {
    int f = 0;
    for (int t = 0; t < T; t++) {
        for (int j = 0; j < durs[t]; j++) {
            if (align) align[f] = t;
            memcpy(out + (size_t)f * C, tenc + (size_t)t * C, (size_t)C * sizeof(float));
            f++;
        }
    }
    return f;
}
