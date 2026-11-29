/*
 * wubumm_kokoro_pred.c - WuBuMM engine: Kokoro prosody predictor, C11.
 *
 * Topology is taken verbatim from the shipped kokoro/modules.py, not from StyleTTS2 memory:
 *
 *   DurationEncoder: 3 x [ BiLSTM(d_model+sty_dim=640 -> 512) ; AdaLayerNorm(sty=128 -> 512) ]
 *                    after each AdaLayerNorm the style vector is re-concatenated, which is why the
 *                    last output is 640 wide, not 512
 *   ProsodyPredictor: BiLSTM(640 -> 512) -> LinearNorm(512 -> 50)   (50 = max_dur bins)
 *
 * PyTorch LSTM gate order is i, f, g, o with bias_ih + bias_hh added, and the reverse direction is
 * a plain LSTM run over the reversed sequence (not a different kernel).
 */
#include <math.h>
#include <string.h>

#include <stdio.h>
#include <stdlib.h>

#include "wubumm_kokoro.h"

/* env-gated stage dump (KOKORO_DEBUG=<dir>), token-major [T,C] */
static void dbg(const char *tag, const float *v, int T, int C) {
    const char *dir = getenv("KOKORO_DEBUG");
    if (!dir || !*dir) return;
    char path[512];
    snprintf(path, sizeof(path), "%s/c_%s.bin", dir, tag);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(&C, 4, 1, f);
    fwrite(&T, 4, 1, f);
    fwrite(v, sizeof(float), (size_t)T * C, f);
    fclose(f);
}

static float sigmoidf_(float v) { return 1.0f / (1.0f + expf(-v)); }

/* One LSTM direction over the whole sequence. out is [T, H]. scratch: 4H gates + H cell + H hidden */
static void lstm_dir(const float *x, int T, int I, int H,
                     const float *wih, const float *whh, const float *bih, const float *bhh,
                     int reverse, float *out, float *scratch) {
    float *gates = scratch;          /* [4H] */
    float *c = scratch + 4 * H;      /* [H]  */
    float *h = c + H;                /* [H]  */
    memset(c, 0, (size_t)H * sizeof(float));
    memset(h, 0, (size_t)H * sizeof(float));

    for (int step = 0; step < T; step++) {
        const int t = reverse ? (T - 1 - step) : step;
        const float *xt = x + (size_t)t * I;
        /* gates = W_ih x + b_ih + W_hh h + b_hh */
        for (int r = 0; r < 4 * H; r++) gates[r] = bih[r] + bhh[r];
        for (int r = 0; r < 4 * H; r++) {
            const float *wr = wih + (size_t)r * I;
            float acc = 0.0f;
            for (int k = 0; k < I; k++) acc += wr[k] * xt[k];
            gates[r] += acc;
        }
        for (int r = 0; r < 4 * H; r++) {
            const float *wr = whh + (size_t)r * H;
            float acc = 0.0f;
            for (int k = 0; k < H; k++) acc += wr[k] * h[k];
            gates[r] += acc;
        }
        for (int j = 0; j < H; j++) {
            const float i_g = sigmoidf_(gates[j]);
            const float f_g = sigmoidf_(gates[H + j]);
            const float g_g = tanhf(gates[2 * H + j]);
            const float o_g = sigmoidf_(gates[3 * H + j]);
            c[j] = f_g * c[j] + i_g * g_g;
            h[j] = o_g * tanhf(c[j]);
            out[(size_t)t * H + j] = h[j];
        }
    }
}

void kokoro_bilstm(const float *x, int T, int I, int H,
                   const float *wih, const float *whh, const float *bih, const float *bhh,
                   const float *wih_r, const float *whh_r, const float *bih_r, const float *bhh_r,
                   float *out, float *scratch) {
    /* forward direction writes columns [0,H), reverse writes [H,2H) */
    float *tmp = scratch + 6 * H;            /* [T*H] staging for one direction */
    lstm_dir(x, T, I, H, wih, whh, bih, bhh, 0, tmp, scratch);
    for (int t = 0; t < T; t++)
        memcpy(out + (size_t)t * 2 * H, tmp + (size_t)t * H, (size_t)H * sizeof(float));
    lstm_dir(x, T, I, H, wih_r, whh_r, bih_r, bhh_r, 1, tmp, scratch);
    for (int t = 0; t < T; t++)
        memcpy(out + (size_t)t * 2 * H + H, tmp + (size_t)t * H, (size_t)H * sizeof(float));
}

/* AdaLayerNorm: x [T,C] normalised per token (no affine), then scaled by fc(style) split in halves. */
void kokoro_ada_ln(float *x, int T, int C, const float *style, int D,
                   const float *fc_w, const float *fc_b, float *gb) {
    /* gb: [2C] holds gamma|beta */
    for (int r = 0; r < 2 * C; r++) {
        const float *wr = fc_w + (size_t)r * D;
        float acc = fc_b ? fc_b[r] : 0.0f;
        for (int k = 0; k < D; k++) acc += wr[k] * style[k];
        gb[r] = acc;
    }
    const float *gamma = gb, *beta = gb + C;
    for (int t = 0; t < T; t++) {
        float *xt = x + (size_t)t * C;
        float mean = 0.0f, var = 0.0f;
        for (int i = 0; i < C; i++) mean += xt[i];
        mean /= (float)C;
        for (int i = 0; i < C; i++) { float d = xt[i] - mean; var += d * d; }
        var /= (float)C;
        const float inv = 1.0f / sqrtf(var + KOKORO_LN_EPS_ADALN);
        for (int i = 0; i < C; i++)
            xt[i] = (xt[i] - mean) * inv * (1.0f + gamma[i]) + beta[i];
    }
}

int kokoro_dur_enc_scratch(int T) {
    /* layout in kokoro_duration_encoder: cat [T,640] + mid [T,512] + gb [1024]
     * plus, for each bilstm: 6*H state (H = 256) + T*H staging.
     * An earlier version budgeted T*256 for mid and overran the heap by T*256 floats - the process
     * reached dur_logits and died at free(). */
    return (int)((size_t)T * 640 + (size_t)T * 512 + 1024 + 6 * 256 + (size_t)T * 256);
}

/* DurationEncoder: x [T,512] -> [T,640]. */
void kokoro_duration_encoder(const kokoro_dur_enc_t *e, const float *x, const float *style,
                             int T, float *out, float *scratch) {
    const int C = KOKORO_DEN;             /* 512 */
    const int S = KOKORO_STYLE_DIM;       /* 128 */
    float *cat = scratch;                 /* [T, C+S] */
    float *mid = cat + (size_t)T * (C + S); /* [T, C] */
    float *gb = mid + (size_t)T * C;      /* [2C] */
    float *lstm_scr = gb + 2 * C;

    /* first concat: x || style */
    for (int t = 0; t < T; t++) {
        memcpy(cat + (size_t)t * (C + S), x + (size_t)t * C, (size_t)C * sizeof(float));
        memcpy(cat + (size_t)t * (C + S) + C, style, (size_t)S * sizeof(float));
    }

    for (int b = 0; b < 3; b++) {
        const kokoro_bilstm_t *L = &e->lstm[b];
        kokoro_bilstm(cat, T, C + S, C / 2, L->w_ih, L->w_hh, L->b_ih, L->b_hh,
                      L->w_ih_r, L->w_hh_r, L->b_ih_r, L->b_hh_r, mid, lstm_scr);
        {
            char tag[24];
            snprintf(tag, sizeof(tag), "lstm_b%d", 2 * b);
            dbg(tag, mid, T, C);
        }
        kokoro_ada_ln(mid, T, C, style, S, e->ada_fc_w[b], e->ada_fc_b[b], gb);
        /* re-concat style for the next block (this is what makes the output 640 wide) */
        for (int t = 0; t < T; t++) {
            memcpy(cat + (size_t)t * (C + S), mid + (size_t)t * C, (size_t)C * sizeof(float));
            memcpy(cat + (size_t)t * (C + S) + C, style, (size_t)S * sizeof(float));
        }
        {
            char tag[24];
            snprintf(tag, sizeof(tag), "dur_b%d", 2 * b + 1);
            dbg(tag, cat, T, C + S);
        }
    }
    memcpy(out, cat, (size_t)T * (C + S) * sizeof(float));
}

/* ProsodyPredictor duration path: d [T,640] -> logits [T,50] (and LSTM output [T,512] if wanted). */
void kokoro_predictor_dur(const kokoro_dur_enc_t *e, const float *d, int T,
                          float *lstm_out, float *logits, float *scratch) {
    const int C = KOKORO_DEN;             /* 512 */
    const int S = KOKORO_STYLE_DIM;       /* 128 */
    const kokoro_bilstm_t *L = &e->dur_lstm;   /* duration path uses ProsodyPredictor.lstm */
    kokoro_bilstm(d, T, C + S, C / 2, L->w_ih, L->w_hh, L->b_ih, L->b_hh,
                  L->w_ih_r, L->w_hh_r, L->b_ih_r, L->b_hh_r, lstm_out, scratch);
    for (int t = 0; t < T; t++) {
        const float *y = lstm_out + (size_t)t * C;
        for (int n = 0; n < KOKORO_MAX_DUR; n++) {
            const float *wr = e->dur_w + (size_t)n * C;
            float acc = e->dur_b ? e->dur_b[n] : 0.0f;
            for (int k = 0; k < C; k++) acc += wr[k] * y[k];
            logits[(size_t)t * KOKORO_MAX_DUR + n] = acc;
        }
    }
}
