/*
 * wubumm_rvq_decoder.c — WuBuMM engine: RVQ Depth Decoder inference.
 *
 * 4-layer Qwen2-style transformer that takes (hidden_state[4096] + layer0_token)
 * and produces logits[7][1024] for each of the 7 RVQ layers.
 *
 * Weights are BF16 in the safetensors file; compute in FP32.
 * Self-contained C11, uses WuBuMM native kernels (gemv_bf16 + folded SiLU).
 */
#include "wubumm_rvq_decoder.h"
#include "wubumm_st.h"
#include "wubumm_matmul.h"
#include "wubumm_rmsnorm.h"
#include "wubumm_folded.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ---- Geometry constants ---- */
#define HIDDEN_DIM    4096
#define N_LAYERS      4
#define N_HEADS       16
#define HEAD_DIM      256
#define FFN_DIM       6144
#define N_AUDIO_HEADS 7
#define EMBED_DIM     7168
#define LOGITS_DIM    1024

struct wubumm_rvq_decoder {
    wst_ctx_t *st;  /* safetensors context (kept alive for tensor pointers) */
    const uint16_t *audio_embeddings;    /* [7168, 4096] */
    const uint16_t *pos_embedding;       /* [16, 4096] */
    const uint16_t *projection;           /* [4096, 4096] */
    const uint16_t *norm_weight;          /* [4096] */
    const uint16_t *audio_heads[N_AUDIO_HEADS];  /* [1024, 4096] each */
    const uint16_t *layer_norm1[N_LAYERS];
    const uint16_t *layer_to_q[N_LAYERS];
    const uint16_t *layer_to_k[N_LAYERS];
    const uint16_t *layer_to_v[N_LAYERS];
    const uint16_t *layer_to_out[N_LAYERS];
    const uint16_t *layer_norm2[N_LAYERS];
    const uint16_t *layer_gate[N_LAYERS];
    const uint16_t *layer_up[N_LAYERS];
    const uint16_t *layer_down[N_LAYERS];
    float *norm_f32;
    float  norm1_f32[N_LAYERS][HIDDEN_DIM];
    float  norm2_f32[N_LAYERS][HIDDEN_DIM];
    float *x;
    float *q;
    float *ffn_gate;
    float *ffn_up;
};

static inline float bf16_to_f32(uint16_t b) {
    uint32_t v = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &v, 4);
    return f;
}

static void bf16_row_to_f32(const uint16_t *src, float *dst, int n) {
    for (int i = 0; i < n; i++) dst[i] = bf16_to_f32(src[i]);
}

wubumm_rvq_decoder_t *wubumm_rvq_decoder_create(const char *path)
{
    wst_ctx_t *st = wst_open(path);
    if (!st) return NULL;

    wubumm_rvq_decoder_t *ctx = (wubumm_rvq_decoder_t *)calloc(1, sizeof(*ctx));
    if (!ctx) { wst_close(st); return NULL; }

    const wst_tensor_t *t;
    
    t = wst_find_tensor(st, "audio_embeddings.weight");
    if (!t) goto fail;
    ctx->audio_embeddings = (const uint16_t *)wst_tensor_raw(st, t);

    t = wst_find_tensor(st, "pos_embedding.weight");
    if (!t) goto fail;
    ctx->pos_embedding = (const uint16_t *)wst_tensor_raw(st, t);

    t = wst_find_tensor(st, "projection.weight");
    if (!t) goto fail;
    ctx->projection = (const uint16_t *)wst_tensor_raw(st, t);

    t = wst_find_tensor(st, "norm.weight");
    if (!t) goto fail;
    ctx->norm_weight = (const uint16_t *)wst_tensor_raw(st, t);
    ctx->norm_f32 = (float *)malloc(HIDDEN_DIM * sizeof(float));
    if (!ctx->norm_f32) goto fail;
    bf16_row_to_f32(ctx->norm_weight, ctx->norm_f32, HIDDEN_DIM);

    for (int i = 0; i < N_AUDIO_HEADS; i++) {
        char key[64];
        snprintf(key, sizeof key, "audio_heads.%d.weight", i);
        t = wst_find_tensor(st, key);
        if (!t) goto fail;
        ctx->audio_heads[i] = (const uint16_t *)wst_tensor_raw(st, t);
    }

    for (int l = 0; l < N_LAYERS; l++) {
        char key[128];

        snprintf(key, sizeof key, "layers.%d.input_layernorm.weight", l);
        t = wst_find_tensor(st, key);
        if (!t) goto fail;
        ctx->layer_norm1[l] = (const uint16_t *)wst_tensor_raw(st, t);
        bf16_row_to_f32(ctx->layer_norm1[l], ctx->norm1_f32[l], HIDDEN_DIM);

        snprintf(key, sizeof key, "layers.%d.attn.to_q.weight", l);
        t = wst_find_tensor(st, key);
        if (!t) goto fail;
        ctx->layer_to_q[l] = (const uint16_t *)wst_tensor_raw(st, t);

        snprintf(key, sizeof key, "layers.%d.attn.to_k.weight", l);
        t = wst_find_tensor(st, key);
        if (!t) goto fail;
        ctx->layer_to_k[l] = (const uint16_t *)wst_tensor_raw(st, t);

        snprintf(key, sizeof key, "layers.%d.attn.to_v.weight", l);
        t = wst_find_tensor(st, key);
        if (!t) goto fail;
        ctx->layer_to_v[l] = (const uint16_t *)wst_tensor_raw(st, t);

        snprintf(key, sizeof key, "layers.%d.attn.to_out.weight", l);
        t = wst_find_tensor(st, key);
        if (!t) goto fail;
        ctx->layer_to_out[l] = (const uint16_t *)wst_tensor_raw(st, t);

        snprintf(key, sizeof key, "layers.%d.post_attention_layernorm.weight", l);
        t = wst_find_tensor(st, key);
        if (!t) goto fail;
        ctx->layer_norm2[l] = (const uint16_t *)wst_tensor_raw(st, t);
        bf16_row_to_f32(ctx->layer_norm2[l], ctx->norm2_f32[l], HIDDEN_DIM);

        snprintf(key, sizeof key, "layers.%d.gate_proj.weight", l);
        t = wst_find_tensor(st, key);
        if (!t) goto fail;
        ctx->layer_gate[l] = (const uint16_t *)wst_tensor_raw(st, t);

        snprintf(key, sizeof key, "layers.%d.up_proj.weight", l);
        t = wst_find_tensor(st, key);
        if (!t) goto fail;
        ctx->layer_up[l] = (const uint16_t *)wst_tensor_raw(st, t);

        snprintf(key, sizeof key, "layers.%d.down_proj.weight", l);
        t = wst_find_tensor(st, key);
        if (!t) goto fail;
        ctx->layer_down[l] = (const uint16_t *)wst_tensor_raw(st, t);
    }

    ctx->x = (float *)malloc(HIDDEN_DIM * sizeof(float));
    ctx->q = (float *)malloc(HIDDEN_DIM * sizeof(float));
    ctx->ffn_gate = (float *)malloc(FFN_DIM * sizeof(float));
    ctx->ffn_up = (float *)malloc(FFN_DIM * sizeof(float));
    if (!ctx->x || !ctx->q || !ctx->ffn_gate || !ctx->ffn_up) goto fail_ws;

    /* Keep safetensors mapping alive — tensor pointers reference mmap'd data */
    ctx->st = st;
    return ctx;

fail_ws:
    free(ctx->ffn_up);
    free(ctx->ffn_gate);
    free(ctx->q);
    free(ctx->x);
fail:
    wst_close(st);
    free(ctx->norm_f32);
    free(ctx);
    return NULL;
}

void wubumm_rvq_decoder_forward(wubumm_rvq_decoder_t *ctx,
                                const float *hidden_state,
                                int layer0_token,
                                float *logits)
{
    if (!ctx || !hidden_state || !logits ||
        layer0_token < 0 || layer0_token >= EMBED_DIM) return;

    /* x = hidden_state + pos_embedding[0] + audio_embeddings[layer0_token] */
    memcpy(ctx->x, hidden_state, HIDDEN_DIM * sizeof(float));
    for (int i = 0; i < HIDDEN_DIM; i++) {
        ctx->x[i] += bf16_to_f32(ctx->pos_embedding[i]);
    }
    const uint16_t *emb_row = ctx->audio_embeddings + (size_t)layer0_token * HIDDEN_DIM;
    for (int i = 0; i < HIDDEN_DIM; i++) {
        ctx->x[i] += bf16_to_f32(emb_row[i]);
    }

    /* Project: x = projection @ x */
    wubumm_gemv_bf16(ctx->projection, ctx->x, ctx->q, HIDDEN_DIM, HIDDEN_DIM);
    memcpy(ctx->x, ctx->q, HIDDEN_DIM * sizeof(float));

    /* 4 transformer layers */
    for (int layer = 0; layer < N_LAYERS; layer++) {
        float *residual = ctx->q;
        memcpy(residual, ctx->x, HIDDEN_DIM * sizeof(float));

        /* Attention */
        wubumm_rmsnorm(ctx->x, ctx->norm1_f32[layer], HIDDEN_DIM, 1e-5f);
        wubumm_gemv_bf16(ctx->layer_to_q[layer], ctx->x, ctx->q, HIDDEN_DIM, HIDDEN_DIM);
        wubumm_gemv_bf16(ctx->layer_to_k[layer], ctx->x, ctx->ffn_gate, HIDDEN_DIM, HIDDEN_DIM);
        wubumm_gemv_bf16(ctx->layer_to_v[layer], ctx->x, ctx->ffn_up, HIDDEN_DIM, HIDDEN_DIM);
        /* Single token: softmax = 1.0, so attn_out = to_out @ V */
        wubumm_gemv_bf16(ctx->layer_to_out[layer], ctx->ffn_up, ctx->q, HIDDEN_DIM, HIDDEN_DIM);
        for (int i = 0; i < HIDDEN_DIM; i++) ctx->x[i] = residual[i] + ctx->q[i];

        /* FFN (SwiGLU) */
        memcpy(residual, ctx->x, HIDDEN_DIM * sizeof(float));
        wubumm_rmsnorm(ctx->x, ctx->norm2_f32[layer], HIDDEN_DIM, 1e-5f);
        wubumm_gemv_bf16(ctx->layer_gate[layer], ctx->x, ctx->ffn_gate, FFN_DIM, HIDDEN_DIM);
        wubumm_gemv_bf16(ctx->layer_up[layer], ctx->x, ctx->ffn_up, FFN_DIM, HIDDEN_DIM);
        for (int i = 0; i < FFN_DIM; i++) {
            float g = ctx->ffn_gate[i];
            float s = 1.0f / (1.0f + expf(-g));
            ctx->ffn_gate[i] = g * s * ctx->ffn_up[i];
        }
        wubumm_gemv_bf16(ctx->layer_down[layer], ctx->ffn_gate, ctx->q, HIDDEN_DIM, FFN_DIM);
        for (int i = 0; i < HIDDEN_DIM; i++) ctx->x[i] = residual[i] + ctx->q[i];
    }

    /* Final norm + output heads */
    wubumm_rmsnorm(ctx->x, ctx->norm_f32, HIDDEN_DIM, 1e-5f);
    for (int h = 0; h < N_AUDIO_HEADS; h++) {
        wubumm_gemv_bf16(ctx->audio_heads[h], ctx->x,
                         logits + (size_t)h * LOGITS_DIM,
                         LOGITS_DIM, HIDDEN_DIM);
    }
}

void wubumm_rvq_decoder_destroy(wubumm_rvq_decoder_t *ctx)
{
    if (!ctx) return;
    if (ctx->st) wst_close(ctx->st);
    free(ctx->norm_f32);
    free(ctx->x);
    free(ctx->q);
    free(ctx->ffn_gate);
    free(ctx->ffn_up);
    free(ctx);
}
