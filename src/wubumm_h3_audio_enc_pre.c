/*
 * wubumm_h3_audio_enc_pre.c - H3 audio VAE encoder: pre_block + posterior heads.
 *
 * Reference (models/minimax_h3/components/audio_autoencoder.py):
 *   MiniMaxH3AudioAttnProjection.forward:
 *       h = proj(norm3(x)) + attn(norm1(x))
 *       return h + mlp(norm2(h))
 *   MiniMaxH3AudioAttnProcessor.__call__:
 *       qkv = Linear(hidden), bias = cat(q_bias, zero_k_bias, v_bias)
 *       q,k,v = reshape(B,T,3,heads,head_dim)
 *       causal attention, then hidden = mean(dim=2)      <- heads are MEAN-pooled
 *       hidden = adaptive_avg_pool1d(hidden, out_dim)    <- 256 -> 32
 *       return attn.proj(hidden)
 *   MiniMaxH3AudioGeGluMlp.forward:
 *       h = norm(h); h = gelu_tanh(w0(h)) * w1(h); return w2(h)
 *
 * The head pooling is the easy thing to get wrong: this is NOT concat-then-project. Attention
 * output is head_dim (256) wide, the 8 heads are averaged feature-wise, and only then does an
 * adaptive average pool collapse 256 -> 32.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubumm_h3_audio_enc.h"


/* Env-gated stage dumper, used only while chasing a defect (H3_ENC_DEBUG=<dir>). It writes the
 * same {int32 C, int32 T, float32} layout as the reference dumper so the two can be diffed by
 * numpy directly. Token-major input is transposed on the way out. */
static void dbg_dump_T(const char *tag, const float *v, int ch, int T, int token_major) {
    const char *dir = getenv("H3_ENC_DEBUG");
    if (!dir || !*dir) return;
    char path[512];
    snprintf(path, sizeof(path), "%s/c_pre_%s.bin", dir, tag);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(&ch, 4, 1, f);
    fwrite(&T, 4, 1, f);
    if (token_major) {
        for (int c = 0; c < ch; c++)
            for (int t = 0; t < T; t++) {
                float x = v[(size_t)t * ch + c];
                fwrite(&x, 4, 1, f);
            }
    } else {
        fwrite(v, sizeof(float), (size_t)ch * T, f);
    }
    fclose(f);
}

void h3_ln_forward(float *x, const float *w, const float *b, int d, float eps) {
    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= (float)d;
    for (int i = 0; i < d; i++) { float t = x[i] - mean; var += t * t; }
    var /= (float)d;
    float inv = 1.0f / sqrtf(var + eps);
    for (int i = 0; i < d; i++)
        x[i] = (x[i] - mean) * inv * (w ? w[i] : 1.0f) + (b ? b[i] : 0.0f);
}

float h3_gelu_tanh(float v) {
    const float k = 0.7978845608028654f;          /* sqrt(2/pi) */
    float x3 = v * v * v;
    return 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * x3)));
}

/* One token through a Linear whose weight is row-major [N, K]. */
static void linear_row(const float *in, const float *w, const float *bias, float *out,
                       int K, int N) {
    for (int n = 0; n < N; n++) {
        const float *wr = w + (size_t)n * K;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += in[k] * wr[k];
        out[n] = bias ? acc + bias[n] : acc;
    }
}

void h3_enc_pre_block_forward(const h3_enc_pre_t *pb, const float *x, float *y,
                              float *mean, float *logs, int T) {
    const int D = H3_ENC_TRUNK_CH;      /* 2048 */
    const int H = H3_ENC_HEADS;         /* 8    */
    const int HD = H3_ENC_HEAD_DIM;     /* 256  */
    const int C = H3_ENC_LATENT_CH;     /* 32   */

    float *xt = (float *)malloc((size_t)T * D * sizeof(float));
    float *n1 = (float *)malloc((size_t)T * D * sizeof(float));
    float *n3 = (float *)malloc((size_t)T * D * sizeof(float));
    float *qkv = (float *)malloc((size_t)T * 3 * D * sizeof(float));
    float *attn = (float *)calloc((size_t)T * HD, sizeof(float));   /* accumulates head-mean */
    float *pooled = (float *)malloc((size_t)T * C * sizeof(float));
    float *attn_out = (float *)malloc((size_t)T * C * sizeof(float));
    float *res = (float *)malloc((size_t)T * C * sizeof(float));
    float *shortcut = (float *)malloc((size_t)T * C * sizeof(float));
    float *mlp_n = (float *)malloc((size_t)C * sizeof(float));
    float *g0 = (float *)malloc((size_t)(2 * C) * sizeof(float));
    float *g1 = (float *)malloc((size_t)(2 * C) * sizeof(float));
    float *q_lin = (float *)malloc((size_t)3 * D * sizeof(float));
    float *scores = (float *)malloc((size_t)T * sizeof(float));

    if (!xt || !n1 || !n3 || !qkv || !attn || !pooled || !attn_out || !res || !shortcut ||
        !mlp_n || !g0 || !g1 || !q_lin || !scores) {
        goto cleanup;
    }

    /* [D, T] -> [T, D] so every per-token op is contiguous */
    for (int t = 0; t < T; t++)
        for (int d = 0; d < D; d++) xt[(size_t)t * D + d] = x[(size_t)d * T + t];

    dbg_dump_T("norm1", n1, D, T, 1);

    /* QKV bias = cat(q_bias, zero_k_bias, v_bias) */
    for (int d = 0; d < D; d++) {
        q_lin[d] = pb->q_bias[d];
        q_lin[D + d] = 0.0f;
        q_lin[2 * D + d] = pb->v_bias[d];
    }

    for (int t = 0; t < T; t++) {
        const float *row = xt + (size_t)t * D;

        memcpy(n1 + (size_t)t * D, row, (size_t)D * sizeof(float));
        h3_ln_forward(n1 + (size_t)t * D, pb->n1_w, pb->n1_b, D, H3_LN_EPS);
        linear_row(n1 + (size_t)t * D, pb->qkv_w, q_lin, qkv + (size_t)t * 3 * D, D, 3 * D);

        memcpy(n3 + (size_t)t * D, row, (size_t)D * sizeof(float));
        h3_ln_forward(n3 + (size_t)t * D, pb->n3_w, pb->n3_b, D, H3_LN_EPS);
        linear_row(n3 + (size_t)t * D, pb->proj_w, pb->proj_b, shortcut + (size_t)t * C, D, C);
    }

    dbg_dump_T("qkv", qkv, 3 * D, T, 1);

    /* causal attention; each head's output is scaled by 1/H and accumulated, which yields the
     * reference's torch.mean(dim=2) without materialising [T, H, HD]. */
    const float scale = 1.0f / sqrtf((float)HD);
    const float head_w = 1.0f / (float)H;
    for (int h = 0; h < H; h++) {
        for (int t = 0; t < T; t++) {
            const float *q = qkv + (size_t)t * 3 * D + (size_t)h * HD;
            float mx = -1e30f;
            for (int s = 0; s <= t; s++) {
                const float *k = qkv + (size_t)s * 3 * D + (size_t)D + (size_t)h * HD;
                float acc = 0.0f;
                for (int d = 0; d < HD; d++) acc += q[d] * k[d];
                acc *= scale;
                scores[s] = acc;
                if (acc > mx) mx = acc;
            }
            float sum = 0.0f;
            for (int s = 0; s <= t; s++) { scores[s] = expf(scores[s] - mx); sum += scores[s]; }
            const float inv = 1.0f / sum;
            float *o = attn + (size_t)t * HD;
            for (int s = 0; s <= t; s++) {
                const float *v = qkv + (size_t)s * 3 * D + (size_t)2 * D + (size_t)h * HD;
                const float w = scores[s] * inv * head_w;
                for (int d = 0; d < HD; d++) o[d] += w * v[d];
            }
        }
    }

    dbg_dump_T("attnmean", attn, HD, T, 1);

    /* adaptive average pool HD -> C over the already head-averaged feature axis */
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < C; c++) {
            const int lo = (c * HD) / C;
            const int hi = ((c + 1) * HD + C - 1) / C;
            float acc = 0.0f;
            for (int d = lo; d < hi; d++) acc += attn[(size_t)t * HD + d];
            pooled[(size_t)t * C + c] = acc / (float)(hi - lo);
        }
        linear_row(pooled + (size_t)t * C, pb->attn_proj_w, pb->attn_proj_b,
                   attn_out + (size_t)t * C, C, C);
        if (t == T - 1) { dbg_dump_T("pooled", pooled, C, T, 1);
                          dbg_dump_T("attnproj", attn_out, C, T, 1);
                          dbg_dump_T("shortcut", shortcut, C, T, 1); }
        for (int c = 0; c < C; c++)
            res[(size_t)t * C + c] = shortcut[(size_t)t * C + c] + attn_out[(size_t)t * C + c];
    }

    dbg_dump_T("res", res, C, T, 1);

    /* GeGLU MLP: h = norm2(res); gelu_tanh(w0 h) * (w1 h); w2 h; y = res + mlp */
    for (int t = 0; t < T; t++) {
        memcpy(mlp_n, res + (size_t)t * C, (size_t)C * sizeof(float));
        /* two LayerNorms in series, not one: AttnProjection applies norm2 to the residual and
         * GeGluMlp then normalises again internally. Collapsing them to a single normalisation
         * keeps the output plausible (cos 0.9999997) which is exactly why it survived until the
         * sub-stage diff. */
        h3_ln_forward(mlp_n, pb->n2_w, pb->n2_b, C, H3_LN_EPS);
        h3_ln_forward(mlp_n, pb->nm_w, pb->nm_b, C, H3_LN_EPS);
        linear_row(mlp_n, pb->w0_w, pb->w0_b, g0, C, 2 * C);
        linear_row(mlp_n, pb->w1_w, pb->w1_b, g1, C, 2 * C);
        for (int i = 0; i < 2 * C; i++) g0[i] = h3_gelu_tanh(g0[i]) * g1[i];
        float out[32];
        linear_row(g0, pb->w2_w, pb->w2_b, out, 2 * C, C);
        for (int c = 0; c < C; c++) y[(size_t)c * T + t] = res[(size_t)t * C + c] + out[c];
    }

    dbg_dump_T("y", y, C, T, 0);

    /* posterior heads: Conv1d(C, C, 1), evaluated per token */
    for (int t = 0; t < T; t++) {
        float tmp[32], m[32], l[32];
        for (int c = 0; c < C; c++) tmp[c] = y[(size_t)c * T + t];
        if (mean) {
            linear_row(tmp, pb->mean_w, pb->mean_b, m, C, C);
            for (int c = 0; c < C; c++) mean[(size_t)c * T + t] = m[c];
        }
        if (logs) {
            linear_row(tmp, pb->logs_w, pb->logs_b, l, C, C);
            for (int c = 0; c < C; c++) logs[(size_t)c * T + t] = l[c];
        }
    }

cleanup:
    free(xt); free(n1); free(n3); free(qkv); free(attn); free(pooled); free(attn_out);
    free(res); free(shortcut); free(mlp_n); free(g0); free(g1); free(q_lin); free(scores);
}
