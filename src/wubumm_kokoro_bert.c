/*
 * wubumm_kokoro_bert.c - WuBuMM engine: Kokoro's ALBERT text encoder, C11.
 *
 * The checkpoint carries exactly ONE tied layer group
 * (`.encoder.albert_layer_groups.0.albert_layers.0`) and Kokoro applies it `num_hidden_layers` = 12
 * times. Assuming 12 distinct blocks would mean loading weights that do not exist.
 *
 * Post-norm order, per HF ALBERT:
 *   x = LN(x + attn(x));   x = LN(x + ffn(x))
 * with exact gelu and eps 1e-12. Attention is bidirectional: Kokoro passes an all-ones mask for an
 * unpadded sequence, so every token attends to every other.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubumm_kokoro.h"

void kokoro_ln(float *x, const float *w, const float *b, int d, float eps) {
    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= (float)d;
    for (int i = 0; i < d; i++) { float t = x[i] - mean; var += t * t; }
    var /= (float)d;
    const float inv = 1.0f / sqrtf(var + eps);
    for (int i = 0; i < d; i++)
        x[i] = (x[i] - mean) * inv * (w ? w[i] : 1.0f) + (b ? b[i] : 0.0f);
}

float kokoro_gelu(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));   /* exact gelu, erf */
}

void kokoro_linear(const float *x, const float *w, const float *b, float *out, int K, int N) {
    for (int n = 0; n < N; n++) {
        const float *wr = w + (size_t)n * K;
        /* float accumulation is kept: a double accumulator was measured to change nothing
         * (cos 0.999998878 either way), which proves the residual lives in the reference's own
         * float32 rounding, not in our summation order. No point paying 2x for it. */
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += x[k] * wr[k];
        out[n] = b ? acc + b[n] : acc;
    }
}


/* env-gated stage dumps (KOKORO_DEBUG=<dir>) so a mismatch can be localised to one layer */
static void dbg(const char *tag, const float *v, int T, int C) {
    const char *dir = getenv("KOKORO_DEBUG");
    if (!dir || !*dir) return;
    char path[512];
    snprintf(path, sizeof(path), "%s/c_%s.bin", dir, tag);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(&C, 4, 1, f);
    fwrite(&T, 4, 1, f);
    fwrite(v, sizeof(float), (size_t)T * C, f);   /* token-major [T, C] */
    fclose(f);
}

void kokoro_bert_encoder(const float *bert, int T, const float *w, const float *b, float *out) {
    /* 768 -> 512: KOKORO_HIDDEN is the input width, KOKORO_DEN the output width */
    for (int t = 0; t < T; t++)
        kokoro_linear(bert + (size_t)t * KOKORO_HIDDEN, w, b, out + (size_t)t * KOKORO_DEN,
                      KOKORO_HIDDEN, KOKORO_DEN);
}

int kokoro_albert_scratch(int T) {
    /* x[T*H] + Q,K,V[T*H each] + ctx[H] + proj[H] + ffn[F] */
    return (int)((size_t)T * KOKORO_HIDDEN * 4 + 2 * KOKORO_HIDDEN + KOKORO_FFN);
}

int kokoro_albert_forward(const kokoro_albert_t *m, const int32_t *ids, int T,
                          float *out, float *scratch) {
    if (!m || !ids || T <= 0 || T > KOKORO_MAX_POS || !out || !scratch) return 1;

    const int D = KOKORO_EMB_DIM, H = KOKORO_HIDDEN, F = KOKORO_FFN;
    const int NH = KOKORO_HEADS, HD = KOKORO_HEAD_DIM;

    float *x = scratch;                              /* [T, H] */
    float *Q = x + (size_t)T * H;                    /* [T, H] */
    float *K = Q + (size_t)T * H;                    /* [T, H] */
    float *V = K + (size_t)T * H;                    /* [T, H] */
    float *ctx = V + (size_t)T * H;                  /* [H] concatenated heads */
    float *proj = ctx + H;                           /* [H] */
    float *ff = proj + H;                            /* [F] */
    float scores[KOKORO_MAX_POS];                    /* one head's row, 2 KiB */

    /* --- embeddings: word + position + token_type(0) -> LN(128) -> 128->768 --- */
    for (int t = 0; t < T; t++) {
        const int id = ids[t];
        float e[KOKORO_EMB_DIM];
        const float *we = m->word_emb + (size_t)id * D;
        const float *pe = m->pos_emb + (size_t)t * D;
        for (int d = 0; d < D; d++) e[d] = we[d] + pe[d] + m->tok_emb[d];
        kokoro_ln(e, m->emb_ln_w, m->emb_ln_b, D, KOKORO_LN_EPS);
        kokoro_linear(e, m->proj_w, m->proj_b, x + (size_t)t * H, D, H);
    }

    dbg("emb", x, T, H);

    const float scale = 1.0f / sqrtf((float)HD);
    const kokoro_albert_layer_t *L = &m->layer;

    for (int layer = 0; layer < KOKORO_LAYERS; layer++) {
        /* q/k/v for all tokens (the layer weights are shared across iterations) */
        for (int t = 0; t < T; t++) {
            const float *xt = x + (size_t)t * H;
            kokoro_linear(xt, L->q_w, L->q_b, Q + (size_t)t * H, H, H);
            kokoro_linear(xt, L->k_w, L->k_b, K + (size_t)t * H, H, H);
            kokoro_linear(xt, L->v_w, L->v_b, V + (size_t)t * H, H, H);
        }

        for (int t = 0; t < T; t++) {
            /* context starts zeroed once per token, then heads accumulate into it */
            memset(ctx, 0, (size_t)H * sizeof(float));
            for (int h = 0; h < NH; h++) {
                const int base = h * HD;
                const float *q = Q + (size_t)t * H + base;
                float mx = -1e30f;
                for (int s = 0; s < T; s++) {
                    const float *k = K + (size_t)s * H + base;
                    float acc = 0.0f;
                    for (int d = 0; d < HD; d++) acc += q[d] * k[d];
                    acc *= scale;
                    scores[s] = acc;
                    if (acc > mx) mx = acc;
                }
                float sum = 0.0f;
                for (int s = 0; s < T; s++) { scores[s] = expf(scores[s] - mx); sum += scores[s]; }
                const float inv = 1.0f / sum;
                float *dst = ctx + base;
                for (int s = 0; s < T; s++) {
                    const float w = scores[s] * inv;
                    const float *v = V + (size_t)s * H + base;
                    for (int d = 0; d < HD; d++) dst[d] += w * v[d];
                }
            }

            /* dense projection, residual, post-norm */
            kokoro_linear(ctx, L->o_w, L->o_b, proj, H, H);
            float *xt = x + (size_t)t * H;
            for (int d = 0; d < H; d++) xt[d] += proj[d];
            kokoro_ln(xt, L->attn_ln_w, L->attn_ln_b, H, KOKORO_LN_EPS);

            /* ffn: 768 -> 2048 -> exact gelu -> 768, residual, post-norm */
            kokoro_linear(xt, L->ffn_w, L->ffn_b, ff, H, F);
            for (int i = 0; i < F; i++) ff[i] = kokoro_gelu(ff[i]);
            kokoro_linear(ff, L->ffn_out_w, L->ffn_out_b, proj, F, H);
            for (int d = 0; d < H; d++) xt[d] += proj[d];
            kokoro_ln(xt, L->out_ln_w, L->out_ln_b, H, KOKORO_LN_EPS);
        }
        {
            char tag[16];
            snprintf(tag, sizeof(tag), "l%d", layer);
            dbg(tag, x, T, H);
        }
    }

    memcpy(out, x, (size_t)T * H * sizeof(float));    /* token-major [T, 768] */
    return 0;
}
