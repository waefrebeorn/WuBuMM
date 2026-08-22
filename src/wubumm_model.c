/*
 * wubumm_model.c — WuBuMM engine: full Qwen3 model forward (Music3 8B LLM).
 *
 * Chains all blocks through wubumm_qwen3 (which uses the AVX2 kernels).
 * Uses a contiguous per-layer weight layout for the block: 12 pointers per
 * layer in this order:
 *   [0] wq, [1] wk, [2] wv, [3] wo,
 *   [4] ffn_w1(gate), [5] ffn_w3(up), [6] ffn_w2(down),
 *   [7] input_layernorm, [8] post_attention_layernorm
 */
#include "wubumm_model.h"
#include "wubumm_qwen3.h"
#include "wubumm_matmul.h"
#include "wubumm_rmsnorm.h"
#include "wubumm_gpu.h"

#include <stdlib.h>
#include <string.h>

struct wubumm_model {
    int hidden, layers, n_q_heads, n_kv_heads, head_dim, ffn, vocab, max_ctx;
    int bf16;
    union {
        struct { const float **block_w; const float *emb, *final_norm, *lm_head; } f;
        struct { const uint16_t **block_w; const uint16_t *emb, *final_norm, *lm_head; } b;
    } w;
    float *k_cache, *v_cache;
    wubumm_qwen3_t **blocks;  /* [layers] */
    float *logits;            /* [vocab] workspace */
    float *emb_f32;           /* F32 embedding (BF16 mode: converted once) */
    float *fin_f32;           /* F32 final norm (BF16 mode) */
};

static int model_common(wubumm_model_t *ctx, int hidden, int layers,
                        int n_q_heads, int n_kv_heads, int head_dim, int ffn,
                        int vocab, int max_ctx, float *k_cache, float *v_cache)
{
    ctx->hidden=hidden; ctx->layers=layers; ctx->n_q_heads=n_q_heads;
    ctx->n_kv_heads=n_kv_heads; ctx->head_dim=head_dim; ctx->ffn=ffn;
    ctx->vocab=vocab; ctx->max_ctx=max_ctx;
    ctx->k_cache=k_cache; ctx->v_cache=v_cache;
    ctx->blocks = (wubumm_qwen3_t **)calloc((size_t)layers, sizeof(wubumm_qwen3_t*));
    ctx->logits = (float *)malloc((size_t)vocab * sizeof(float));
    return ctx->blocks && ctx->logits;
}

static int model_build_blocks(wubumm_model_t *ctx, int bf16)
{
    int H=ctx->hidden, nq=ctx->n_q_heads, kv=ctx->n_kv_heads, hd=ctx->head_dim,
        ff=ctx->ffn, mc=ctx->max_ctx;
    /* Each layer needs its OWN KV cache band: k_cache is a flat buffer of
     * [layers][kv][max_ctx][hd]. GQA addresses k_cache[kvh*max_ctx+pos] with no
     * layer term, so we must offset the base per layer or every layer clobbers
     * the others' cached keys → cross-layer attention corruption (the 36-layer
     * prefill explosion: norm 95240 vs ref 66). */
    size_t stride = (size_t)kv * mc * hd;
    for (int l = 0; l < ctx->layers; l++) {
        float *kc = ctx->k_cache + (size_t)l * stride;
        float *vc = ctx->v_cache + (size_t)l * stride;
        if (bf16) {
            const uint16_t **w = ctx->w.b.block_w + (size_t)l * 9;
            ctx->blocks[l] = wubumm_qwen3_init_bf16(H, nq, kv, hd, ff, mc,
                w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8],
                kc, vc);
        } else {
            const float **w = ctx->w.f.block_w + (size_t)l * 9;
            ctx->blocks[l] = wubumm_qwen3_init(H, nq, kv, hd, ff, mc,
                w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8],
                kc, vc);
        }
        if (!ctx->blocks[l]) return 0;
    }
    return 1;
}

wubumm_model_t *wubumm_model_init(
    int hidden, int layers, int n_q_heads, int n_kv_heads, int head_dim,
    int ffn, int vocab, int max_ctx,
    const float **block_w, const float *emb, const float *final_norm,
    const float *lm_head, float *k_cache, float *v_cache)
{
    if (hidden<=0 || layers<=0 || n_q_heads<=0 || n_kv_heads<=0 ||
        head_dim<=0 || ffn<=0 || vocab<=0 || max_ctx<=0 ||
        !block_w || !emb || !final_norm || !lm_head || !k_cache || !v_cache)
        return NULL;
    wubumm_model_t *ctx = (wubumm_model_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->bf16 = 0;
    ctx->w.f.block_w=block_w; ctx->w.f.emb=emb; ctx->w.f.final_norm=final_norm; ctx->w.f.lm_head=lm_head;
    if (!model_common(ctx, hidden, layers, n_q_heads, n_kv_heads, head_dim, ffn,
                      vocab, max_ctx, k_cache, v_cache)) { wubumm_model_close(ctx); return NULL; }
    if (!model_build_blocks(ctx, 0)) { wubumm_model_close(ctx); return NULL; }
    return ctx;
}

wubumm_model_t *wubumm_model_init_bf16(
    int hidden, int layers, int n_q_heads, int n_kv_heads, int head_dim,
    int ffn, int vocab, int max_ctx,
    const uint16_t **block_w, const uint16_t *emb, const uint16_t *final_norm,
    const uint16_t *lm_head, float *k_cache, float *v_cache)
{
    if (hidden<=0 || layers<=0 || n_q_heads<=0 || n_kv_heads<=0 ||
        head_dim<=0 || ffn<=0 || vocab<=0 || max_ctx<=0 ||
        !block_w || !emb || !final_norm || !lm_head || !k_cache || !v_cache)
        return NULL;
    wubumm_model_t *ctx = (wubumm_model_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->bf16 = 1;
    ctx->w.b.block_w=block_w; ctx->w.b.emb=emb; ctx->w.b.final_norm=final_norm; ctx->w.b.lm_head=lm_head;
    if (!model_common(ctx, hidden, layers, n_q_heads, n_kv_heads, head_dim, ffn,
                      vocab, max_ctx, k_cache, v_cache)) { wubumm_model_close(ctx); return NULL; }
    /* F32 copies for embedding + final norm (BF16 mode) */
    ctx->emb_f32 = (float *)malloc((size_t)vocab * hidden * sizeof(float));
    ctx->fin_f32 = (float *)malloc((size_t)hidden * sizeof(float));
    if (!ctx->emb_f32 || !ctx->fin_f32) { wubumm_model_close(ctx); return NULL; }
    wubumm_bf16_to_f32_row(emb, ctx->emb_f32, (long)vocab*hidden);
    wubumm_bf16_to_f32_row(final_norm, ctx->fin_f32, hidden);
    if (!model_build_blocks(ctx, 1)) { wubumm_model_close(ctx); return NULL; }
    return ctx;
}

void wubumm_model_embed(wubumm_model_t *ctx, float *x, int token_id)
{
    if (!ctx || !x) return;
    if (token_id < 0) token_id = 0;
    if (token_id >= ctx->vocab) token_id = ctx->vocab - 1;
    const float *emb = ctx->bf16 ? ctx->emb_f32 : ctx->w.f.emb;
    memcpy(x, emb + (size_t)token_id * ctx->hidden, (size_t)ctx->hidden * sizeof(float));
}

void wubumm_model_forward(wubumm_model_t *ctx, float *x, int pos)
{
    if (!ctx || !x || pos < 0) return;
    /* GPU path: when enabled, route each block through the GPU forward (falls
     * back to CPU inside wubumm_qwen3_forward_gpu if GPU unavailable). */
    if (wubumm_qwen3_gpu_enabled()) {
        static int gpu_bound = 0;
        if (!gpu_bound) { wubumm_qwen3_gpu_set_gpu(wubumm_gpu_create()); gpu_bound = 1; }
        for (int l = 0; l < ctx->layers; l++)
            wubumm_qwen3_forward_gpu(ctx->blocks[l], x, pos);
        return;
    }
    for (int l = 0; l < ctx->layers; l++) {
        wubumm_qwen3_forward(ctx->blocks[l], x, pos);
    }
}

float *wubumm_model_logits(wubumm_model_t *ctx, const float *x)
{
    if (!ctx || !x) return NULL;
    int H = ctx->hidden;
    /* final RMSNorm on a copy; use the F32 final-norm copy in BF16 mode */
    float *tmp = (float *)malloc((size_t)H * sizeof(float));
    if (!tmp) return NULL;
    memcpy(tmp, x, (size_t)H * sizeof(float));
    const float *fn = ctx->bf16 ? ctx->fin_f32 : ctx->w.f.final_norm;
    wubumm_rmsnorm(tmp, fn, H, 1e-5f);
    if (ctx->bf16) {
        wubumm_gemv_bf16_mt(ctx->w.b.lm_head, tmp, ctx->logits, ctx->vocab, H);
    } else {
        wubumm_gemv_f32(ctx->w.f.lm_head, tmp, ctx->logits, ctx->vocab, H);
    }
    free(tmp);
    return ctx->logits;
}

void wubumm_model_close(wubumm_model_t *ctx)
{
    if (!ctx) return;
    if (ctx->blocks) {
        for (int l = 0; l < ctx->layers; l++) if (ctx->blocks[l]) wubumm_qwen3_close(ctx->blocks[l]);
        free(ctx->blocks);
    }
    free(ctx->logits);
    free(ctx->emb_f32);
    free(ctx->fin_f32);
    free(ctx);
}
