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
#include <stdio.h>

/* Debug stagedump (set by harness to trace a specific layer's intermediates). */
int g_dbg_dump = 0;
int g_dbg_layer = -1;
int g_cur_layer = -1;  /* set by harness before each forward() call */
int g_cur_pos = 0;     /* 0 or 1 — position tag for dump filenames */
static void dbg_dump(const char *stage, int layer, const float *v, long n){
    if (!g_dbg_dump) return;
    double nn = 0; for (long i = 0; i < n; i++) nn += (double)v[i]*v[i];
    fprintf(stderr, "  [L%d] %-9s n=%ld rms=%.5f first3=[%.5f,%.5f,%.5f]\n",
            layer, stage, n, sqrtf((float)(nn/n)), v[0], v[1], v[2]);
    if (g_cur_layer == layer) {
        char fn[80]; snprintf(fn, sizeof fn, "build/dbg_L%d_pos%d_%s.bin", layer, g_cur_pos, stage);
        FILE *f = fopen(fn, "wb"); if (f) { fwrite(v, sizeof(float), (size_t)n, f); fclose(f); }
        fprintf(stderr, "DBGDUMP L%d pos%d %s rms=%.5f first=[%.5f,%.5f,%.5f]\n", layer, g_cur_pos, stage,
                sqrtf((float)(nn/n)), v[0], v[1], v[2]);
    }
}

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
    /* Qwen3 QK-norm + RoPE (required for Qwen3-8B and 0.8B; NULL => legacy no-op) */
    const float *q_norm;   /* [q_heads*head_dim] per-head RMSNorm weight */
    const float *k_norm;   /* [kv_heads*head_dim] per-head RMSNorm weight */
    float rope_base;       /* RoPE base (Qwen3 = 10000.0f) */
    int has_qk_norm;      /* 1 => apply q_norm/k_norm + RoPE */
};

/* Extended init WITH Qwen3 QK-norm + RoPE (use for real Qwen3 / small Qwen).
 * q_norm/k_norm are per-head RMSNorm weights [heads*head_dim]. rope_base=10000. */
wubumm_qwen3_t *wubumm_qwen3_init_ex(
    int hidden, int n_q_heads, int n_kv_heads, int head_dim, int ffn,
    int max_ctx,
    const float *wq, const float *wk, const float *wv, const float *wo,
    const float *ffn_w1, const float *ffn_w3, const float *ffn_w2,
    const float *norm1_w, const float *norm2_w,
    const float *q_norm_w, const float *k_norm_w, float rope_base,
    float *k_cache, float *v_cache);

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
    ctx->q  = (float *)malloc((size_t)n_q_heads * head_dim * sizeof(float) * 2);
    ctx->attn_out = (float *)malloc((size_t)n_q_heads * head_dim * sizeof(float) * 2);
    ctx->k  = (float *)malloc((size_t)head_dim * sizeof(float) * 2);
    ctx->v  = (float *)malloc((size_t)head_dim * sizeof(float) * 2);
    ctx->ffn_in = (float *)malloc((size_t)ffn * sizeof(float) * 2);
    ctx->ffn2 = (float *)malloc((size_t)ffn * sizeof(float) * 2);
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
    ctx->rope_base = 10000.0f;   /* safe default; init_ex overrides (Qwen3=1e6) */
    ctx->has_qk_norm = 0;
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
    ctx->rope_base = 10000.0f;   /* safe default; init_ex overrides (Qwen3=1e6) */
    ctx->has_qk_norm = 0;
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

/* HF Qwen3 RoPE: rotate pairs (i, i+dim/2) by angle = pos / base^(2i/dim). */
static void wubumm_rope_apply(float *v, int dim, int pos, float base) {
    int half = dim / 2;
    for (int i = 0; i < half; i++) {
        float freq = 1.0f / powf(base, 2.0f * (float)i / (float)dim);
        float angle = (float)pos * freq;
        float c = cosf(angle), s = sinf(angle);
        float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

wubumm_qwen3_t *wubumm_qwen3_init_ex(
    int hidden, int n_q_heads, int n_kv_heads, int head_dim, int ffn,
    int max_ctx,
    const float *wq, const float *wk, const float *wv, const float *wo,
    const float *ffn_w1, const float *ffn_w3, const float *ffn_w2,
    const float *norm1_w, const float *norm2_w,
    const float *q_norm_w, const float *k_norm_w, float rope_base,
    float *k_cache, float *v_cache)
{
    wubumm_qwen3_t *ctx = wubumm_qwen3_init(hidden, n_q_heads, n_kv_heads, head_dim,
        ffn, max_ctx, wq, wk, wv, wo, ffn_w1, ffn_w3, ffn_w2,
        norm1_w, norm2_w, k_cache, v_cache);
    if (!ctx) return NULL;
    ctx->q_norm = q_norm_w; ctx->k_norm = k_norm_w;
    ctx->rope_base = rope_base > 0 ? rope_base : 10000.0f;
    ctx->has_qk_norm = (q_norm_w && k_norm_w) ? 1 : 0;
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
    wubumm_rmsnorm(x, n1, H, 1e-6f);
    if (g_dbg_dump) dbg_dump("ln1", g_cur_layer, x, H);
    if (ctx->bf16) {
        wubumm_gemv_bf16_mt(ctx->w.b.wq, x, ctx->q, (long)qh*hd, H);
        for (int h = 0; h < kvh; h++) {
            wubumm_gemv_bf16(ctx->w.b.wk + (size_t)h*hd*H, x, ctx->k, hd, H);
            wubumm_gemv_bf16(ctx->w.b.wv + (size_t)h*hd*H, x, ctx->v, hd, H);
            if (ctx->has_qk_norm) {
                wubumm_rmsnorm(ctx->k, ctx->k_norm, hd, 1e-6f);
                wubumm_rope_apply(ctx->k, hd, pos, ctx->rope_base);
            }
            wubumm_gqa_cache_kv(ctx->attn, h, pos, ctx->k, ctx->v);
        }
        if (g_dbg_dump) { dbg_dump("v0", g_cur_layer, ctx->v, hd); dbg_dump("k0", g_cur_layer, ctx->k, hd); }
        if (ctx->has_qk_norm) {
            for (int h = 0; h < qh; h++)
                wubumm_rmsnorm(ctx->q + (size_t)h*hd, ctx->q_norm, hd, 1e-6f);
            for (int h = 0; h < qh; h++)
                wubumm_rope_apply(ctx->q + h*hd, hd, pos, ctx->rope_base);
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
            if (h == 0 && g_dbg_dump) dbg_dump("vh0_raw", g_cur_layer, ctx->v, hd);
            if (ctx->has_qk_norm) {
                wubumm_rmsnorm(ctx->k, ctx->k_norm, hd, 1e-6f);
                wubumm_rope_apply(ctx->k, hd, pos, ctx->rope_base);
            }
            wubumm_gqa_cache_kv(ctx->attn, h, pos, ctx->k, ctx->v);
        }
        if (g_dbg_dump) { dbg_dump("v0", g_cur_layer, ctx->v, hd); dbg_dump("k0", g_cur_layer, ctx->k, hd); }
        if (ctx->has_qk_norm)
            for (int h = 0; h < qh; h++)
                { wubumm_rmsnorm(ctx->q + (size_t)h*hd, ctx->q_norm, hd, 1e-6f);
                  wubumm_rope_apply(ctx->q + h*hd, hd, pos, ctx->rope_base); }
        /* GQA decode over positions 0..pos */
        wubumm_gqa_decode(ctx->attn, ctx->q, pos + 1, ctx->attn_out);
        /* x = residual + wo·attn_out */
        wubumm_gemv_f32(ctx->w.f.wo, ctx->attn_out, x, H, (long)qh*hd);
    }
    if (g_dbg_dump) dbg_dump("attn", g_cur_layer, ctx->attn_out, (long)qh*hd);
    for (int i = 0; i < H; i++) x[i] += residual[i];
    if (g_dbg_dump) dbg_dump("postattn", g_cur_layer, x, H);
    if (pos == 0) fprintf(stderr, "CPU x2[:4]=%.4f %.4f %.4f %.4f\n", x[0],x[1],x[2],x[3]);

    /* ===== FFN (SiLU-gated, Qwen3 pre-norm) ===== */
    memcpy(residual, x, (size_t)H * sizeof(float));
    wubumm_rmsnorm(x, n2, H, 1e-6f);
    if (g_dbg_dump) dbg_dump("ln2", g_cur_layer, x, H);
    if (ctx->bf16) {
        wubumm_gemv_bf16_mt(ctx->w.b.w1, x, ctx->ffn_in, ff, H);
        wubumm_gemv_bf16_mt(ctx->w.b.w3, x, ctx->ffn2, ff, H);
    } else {
        /* ffn_in = w1·x (gate branch), ffn2 = w3·x (up branch) */
        wubumm_gemv_f32(ctx->w.f.w1, x, ctx->ffn_in, ff, H);
        wubumm_gemv_f32(ctx->w.f.w3, x, ctx->ffn2, ff, H);
    }
    /* SwiGLU: h = silu(gate) * up ;  out = w2·h
     * gate = ffn_in (w1·x), up = ffn2 (w3·x). SiLU hits the GATE, then * up. */
    for (int i = 0; i < ff; i++) ctx->ffn_in[i] = wubumm_silu_folded(ctx->ffn_in[i]) * ctx->ffn2[i];
    if (g_dbg_dump) dbg_dump("gate", g_cur_layer, ctx->ffn_in, ff);
    /* x = residual + w2·(gate*up) */
    if (ctx->bf16) {
        wubumm_gemv_bf16_mt(ctx->w.b.w2, ctx->ffn_in, x, H, ff);
    } else {
        wubumm_gemv_f32(ctx->w.f.w2, ctx->ffn_in, x, H, ff);
    }
    for (int i = 0; i < H; i++) x[i] += residual[i];
    if (g_dbg_dump) dbg_dump("out", g_cur_layer, x, H);
    if (pos == 0) fprintf(stderr, "CPU xf[:4]=%.4f %.4f %.4f %.4f\n", x[0],x[1],x[2],x[3]);
    free(residual);
}

void wubumm_qwen3_get_view(wubumm_qwen3_t *ctx, wubumm_qwen3_wview_t *v)
{
    if (!ctx || !v) return;
    v->hidden = ctx->hidden; v->n_q_heads = ctx->n_q_heads; v->n_kv_heads = ctx->n_kv_heads;
    v->head_dim = ctx->head_dim; v->ffn = ctx->ffn; v->bf16 = ctx->bf16;
    v->rope_base = ctx->rope_base; v->has_qk_norm = ctx->has_qk_norm;
    v->k_cache = ctx->k_cache; v->v_cache = ctx->v_cache;
    if (ctx->bf16) {
        v->wq = ctx->w.b.wq; v->wk = ctx->w.b.wk; v->wv = ctx->w.b.wv; v->wo = ctx->w.b.wo;
        v->w1 = ctx->w.b.w1; v->w3 = ctx->w.b.w3; v->w2 = ctx->w.b.w2;
        v->n1 = ctx->w.b.n1; v->n2 = ctx->w.b.n2;
    } else {
        v->wq = ctx->w.f.wq; v->wk = ctx->w.f.wk; v->wv = ctx->w.f.wv; v->wo = ctx->w.f.wo;
        v->w1 = ctx->w.f.w1; v->w3 = ctx->w.f.w3; v->w2 = ctx->w.f.w2;
        v->n1 = ctx->w.f.n1; v->n2 = ctx->w.f.n2;
    }
    v->q_norm = ctx->q_norm; v->k_norm = ctx->k_norm;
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
