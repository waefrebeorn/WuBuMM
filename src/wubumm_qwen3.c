/*
 * wubumm_qwen3.c — WuBuMM engine: Qwen3 transformer block forward (Music3 8B).
 *
 * Built entirely on the WuBuMM native kernels (AVX2 matmul, RMSNorm, GQA,
 * folded SiLU). Decode-mode (one token per call), which dominates generation.
 */
#include "wubumm_qwen3.h"
#include "wubumm_matmul.h"
#include "wubumm_rmsnorm.h"
#include "wubumm_gqa.h"
#include "wubumm_folded.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

struct wubumm_qwen3 {
    int hidden, n_q_heads, n_kv_heads, head_dim, ffn;
    int bf16;                     /* 1 = weights are BF16 (fast path) */
    union {
        struct { const float *wq, *wk, *wv, *wo, *w1, *w3, *w2, *n1, *n2; } f;
        struct { const uint16_t *wq, *wk, *wv, *wo, *w1, *w3, *w2, *n1, *n2; } b;
    } w;
    float *k_cache, *v_cache;
    wubumm_gqa_t *attn;
    /* workspaces */
    float *q;         /* [q_heads*head_dim] */
    float *attn_out;  /* [q_heads*head_dim] */
    float *k;         /* [head_dim] */
    float *v;         /* [head_dim] */
    float *ffn_in;    /* [ffn] */
    float *ffn2;      /* [ffn] */
    float *norm1_f32; /* F32 copy of norm1 (BF16 mode) — RMSNorm needs F32 weights */
    float *norm2_f32; /* F32 copy of norm2 (BF16 mode) */
};

static int common_init(wubumm_qwen3_t *ctx, int hidden, int n_q_heads,
                       int n_kv_heads, int head_dim, int ffn, int max_ctx,
                       float *k_cache, float *v_cache)
{
    ctx->hidden = hidden; ctx->n_q_heads = n_q_heads; ctx->n_kv_heads = n_kv_heads;
    ctx->head_dim = head_dim; ctx->ffn = ffn;
    ctx->k_cache = k_cache; ctx->v_cache = v_cache;
    float scale = 1.0f / sqrtf((float)head_dim);
    ctx->attn = wubumm_gqa_init(n_q_heads, n_kv_heads, head_dim, scale, max_ctx,
                                k_cache, v_cache);
    if (!ctx->attn) return 0;
    ctx->q  = (float *)malloc((size_t)n_q_heads * head_dim * sizeof(float));
    ctx->attn_out = (float *)malloc((size_t)n_q_heads * head_dim * sizeof(float));
    ctx->k  = (float *)malloc((size_t)head_dim * sizeof(float));
    ctx->v  = (float *)malloc((size_t)head_dim * sizeof(float));
    ctx->ffn_in = (float *)malloc((size_t)ffn * sizeof(float));
    ctx->ffn2 = (float *)malloc((size_t)ffn * sizeof(float));
    return ctx->q && ctx->attn_out && ctx->k && ctx->v && ctx->ffn_in && ctx->ffn2;
}

wubumm_qwen3_t *wubumm_qwen3_init(
    int hidden, int n_q_heads, int n_kv_heads, int head_dim, int ffn,
    int max_ctx,
    const float *wq, const float *wk, const float *wv, const float *wo,
    const float *ffn_w1, const float *ffn_w3, const float *ffn_w2,
    const float *norm1_w, const float *norm2_w,
    float *k_cache, float *v_cache)
{
    if (hidden <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
        ffn <= 0 || max_ctx <= 0 || !wq || !wk || !wv || !wo ||
        !ffn_w1 || !ffn_w3 || !ffn_w2 || !k_cache || !v_cache) return NULL;
    if (n_q_heads % n_kv_heads != 0) return NULL;

    wubumm_qwen3_t *ctx = (wubumm_qwen3_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->bf16 = 0;
    ctx->w.f.wq=wq; ctx->w.f.wk=wk; ctx->w.f.wv=wv; ctx->w.f.wo=wo;
    ctx->w.f.w1=ffn_w1; ctx->w.f.w3=ffn_w3; ctx->w.f.w2=ffn_w2;
    ctx->w.f.n1=norm1_w; ctx->w.f.n2=norm2_w;
    if (!common_init(ctx, hidden, n_q_heads, n_kv_heads, head_dim, ffn, max_ctx,
                     k_cache, v_cache)) { wubumm_qwen3_close(ctx); return NULL; }
    return ctx;
}

wubumm_qwen3_t *wubumm_qwen3_init_bf16(
    int hidden, int n_q_heads, int n_kv_heads, int head_dim, int ffn,
    int max_ctx,
    const uint16_t *wq, const uint16_t *wk, const uint16_t *wv, const uint16_t *wo,
    const uint16_t *ffn_w1, const uint16_t *ffn_w3, const uint16_t *ffn_w2,
    const uint16_t *norm1_w, const uint16_t *norm2_w,
    float *k_cache, float *v_cache)
{
    if (hidden <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
        ffn <= 0 || max_ctx <= 0 || !wq || !wk || !wv || !wo ||
        !ffn_w1 || !ffn_w3 || !ffn_w2 || !k_cache || !v_cache) return NULL;
    if (n_q_heads % n_kv_heads != 0) return NULL;

    wubumm_qwen3_t *ctx = (wubumm_qwen3_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->bf16 = 1;
    ctx->w.b.wq=wq; ctx->w.b.wk=wk; ctx->w.b.wv=wv; ctx->w.b.wo=wo;
    ctx->w.b.w1=ffn_w1; ctx->w.b.w3=ffn_w3; ctx->w.b.w2=ffn_w2;
    ctx->w.b.n1=norm1_w; ctx->w.b.n2=norm2_w;
    /* RMSNorm weights must be F32 — convert the BF16 norm weights to F32 now. */
    ctx->norm1_f32 = (float *)malloc((size_t)hidden * sizeof(float));
    ctx->norm2_f32 = (float *)malloc((size_t)hidden * sizeof(float));
    if (!ctx->norm1_f32 || !ctx->norm2_f32) { wubumm_qwen3_close(ctx); return NULL; }
    wubumm_bf16_to_f32_row(norm1_w, ctx->norm1_f32, hidden);  /* bf16->f32 */
    wubumm_bf16_to_f32_row(norm2_w, ctx->norm2_f32, hidden);
    if (!common_init(ctx, hidden, n_q_heads, n_kv_heads, head_dim, ffn, max_ctx,
                     k_cache, v_cache)) { wubumm_qwen3_close(ctx); return NULL; }
    return ctx;
}

void wubumm_qwen3_forward(wubumm_qwen3_t *ctx, float *x, int pos)
{
    if (!ctx || !x || pos < 0) return;
    int H = ctx->hidden;
    int qh = ctx->n_q_heads, kvh = ctx->n_kv_heads, hd = ctx->head_dim;
    int ff = ctx->ffn;
    float *residual = (float *)malloc((size_t)H * sizeof(float));
    if (!residual) return;

    /* ===== Self-attention (Qwen3 pre-norm: RMSNorm THEN attention) ===== */
    memcpy(residual, x, (size_t)H * sizeof(float));   /* save for residual add */
    const float *n1 = ctx->bf16 ? ctx->norm1_f32 : ctx->w.f.n1;
    const float *n2 = ctx->bf16 ? ctx->norm2_f32 : ctx->w.f.n2;
    wubumm_rmsnorm(x, n1, H, 1e-5f);
    if (ctx->bf16) {
        wubumm_gemv_bf16_mt(ctx->w.b.wq, x, ctx->q, (long)qh*hd, H);
        for (int h = 0; h < kvh; h++) {
            wubumm_gemv_bf16(ctx->w.b.wk + (size_t)h*hd*H, x, ctx->k, hd, H);
            wubumm_gemv_bf16(ctx->w.b.wv + (size_t)h*hd*H, x, ctx->v, hd, H);
            wubumm_gqa_cache_kv(ctx->attn, h, pos, ctx->k, ctx->v);
        }
        wubumm_gqa_decode(ctx->attn, ctx->q, pos + 1, ctx->attn_out);
        wubumm_gemv_bf16_mt(ctx->w.b.wo, ctx->attn_out, x, H, (long)qh*hd);
    } else {
        /* q = wq·x  [hidden -> q_heads*head_dim] */
        wubumm_gemv_f32(ctx->w.f.wq, x, ctx->q, (long)qh*hd, H);
        /* k = wk·x, v = wv·x (per KV head — 4 query heads share each) */
        for (int h = 0; h < kvh; h++) {
            wubumm_gemv_f32(ctx->w.f.wk + (size_t)h*hd*H, x, ctx->k, hd, H);
            wubumm_gemv_f32(ctx->w.f.wv + (size_t)h*hd*H, x, ctx->v, hd, H);
            wubumm_gqa_cache_kv(ctx->attn, h, pos, ctx->k, ctx->v);
        }
        /* GQA decode over positions 0..pos */
        wubumm_gqa_decode(ctx->attn, ctx->q, pos + 1, ctx->attn_out);
        /* x = residual + wo·attn_out */
        wubumm_gemv_f32(ctx->w.f.wo, ctx->attn_out, x, H, (long)qh*hd);
    }
    for (int i = 0; i < H; i++) x[i] += residual[i];

    /* ===== FFN (SiLU-gated, Qwen3 pre-norm) ===== */
    memcpy(residual, x, (size_t)H * sizeof(float));
    wubumm_rmsnorm(x, n2, H, 1e-5f);
    if (ctx->bf16) {
        wubumm_gemv_bf16_mt(ctx->w.b.w1, x, ctx->ffn_in, ff, H);
        wubumm_gemv_bf16_mt(ctx->w.b.w3, x, ctx->ffn2, ff, H);
    } else {
        /* ffn_in = w1·x (gate branch), ffn2 = w3·x (up branch) */
        wubumm_gemv_f32(ctx->w.f.w1, x, ctx->ffn_in, ff, H);
        wubumm_gemv_f32(ctx->w.f.w3, x, ctx->ffn2, ff, H);
    }
    for (int i = 0; i < ff; i++) ctx->ffn_in[i] *= wubumm_silu_folded(ctx->ffn2[i]);
    /* x = residual + w2·(gate*up) */
    if (ctx->bf16) {
        wubumm_gemv_bf16_mt(ctx->w.b.w2, ctx->ffn_in, x, H, ff);
    } else {
        wubumm_gemv_f32(ctx->w.f.w2, ctx->ffn_in, x, H, ff);
    }
    for (int i = 0; i < H; i++) x[i] += residual[i];
    free(residual);
}

void wubumm_qwen3_close(wubumm_qwen3_t *ctx)
{
    if (!ctx) return;
    wubumm_gqa_close(ctx->attn);
    free(ctx->q); free(ctx->attn_out); free(ctx->k); free(ctx->v);
    free(ctx->ffn_in); free(ctx->ffn2);
    free(ctx->norm1_f32); free(ctx->norm2_f32);
    free(ctx);
}
