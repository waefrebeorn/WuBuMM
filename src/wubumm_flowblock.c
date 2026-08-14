/*
 * wubumm_flowblock.c — WuBuMM engine: MiniMax-Music3 flow-matching transformer
 * block (2.4B denoiser). DiT-style pre-norm with gated SiLU FFN.
 *
 * Uses the WuBuMM AVX2 kernels (matmul, rmsnorm, folded SiLU) + GQA attention.
 * F32 and BF16 weight paths. Self-contained, opaque struct.
 */
#include "wubumm_flowblock.h"
#include "wubumm_matmul.h"
#include "wubumm_rmsnorm.h"
#include "wubumm_folded.h"
#include "wubumm_gqa.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

struct wubumm_flowblock {
    int d, inner, n_heads, n_kv_heads, head_dim, rotary_dim, max_ctx;
    int bf16;
    union {
        struct {
            const float *to_q, *to_k, *to_v, *to_out;
            const float *ff_in, *ff_out;
            const float *ff_in_bias, *ff_out_bias;
            const float *n1w, *n1b, *n2w, *n2b;
        } f;
        struct {
            const uint16_t *to_q, *to_k, *to_v, *to_out;
            const uint16_t *ff_in, *ff_out;
            const uint16_t *ff_in_bias, *ff_out_bias;
            const uint16_t *n1w, *n1b, *n2w, *n2b;
        } b;
    } w;
    float *n1w_f32, *n1b_f32, *n2w_f32, *n2b_f32;   /* norm copies (BF16 mode) */
    float *fbin_f32, *fbout_f32;                    /* FFN bias copies (BF16 mode) */
    float *k_cache, *v_cache;
    wubumm_gqa_t *attn;
    /* workspaces */
    float *q, *attn_out, *k, *v;   /* attention */
    float *ff_gate, *ff_up, *ff_out_wk;  /* FFN (each [inner] or [d]) */
    float *t_add;                  /* [d] residual for time emb */
};

static int common_init(wubumm_flowblock_t *ctx, int d, int inner, int n_heads,
                       int n_kv_heads, int head_dim, int max_ctx,
                       float *k_cache, float *v_cache)
{
    ctx->d=d; ctx->inner=inner; ctx->n_heads=n_heads; ctx->n_kv_heads=n_kv_heads;
    ctx->head_dim=head_dim; ctx->max_ctx=max_ctx;
    ctx->k_cache=k_cache; ctx->v_cache=v_cache;
    if (n_heads % n_kv_heads != 0) return 0;
    float scale = 1.0f / sqrtf((float)head_dim);
    ctx->attn = wubumm_gqa_init(n_heads, n_kv_heads, head_dim, scale, max_ctx,
                                k_cache, v_cache);
    if (!ctx->attn) return 0;
    ctx->q = (float*)malloc((size_t)n_heads*head_dim*sizeof(float));
    ctx->attn_out = (float*)malloc((size_t)n_heads*head_dim*sizeof(float));
    ctx->k = (float*)malloc((size_t)head_dim*sizeof(float));
    ctx->v = (float*)malloc((size_t)head_dim*sizeof(float));
    ctx->ff_gate = (float*)malloc((size_t)inner*sizeof(float));
    ctx->ff_up = (float*)malloc((size_t)inner*sizeof(float));
    ctx->ff_out_wk = (float*)malloc((size_t)d*sizeof(float));
    ctx->t_add = (float*)malloc((size_t)d*sizeof(float));
    return ctx->q && ctx->attn_out && ctx->k && ctx->v && ctx->ff_gate &&
           ctx->ff_up && ctx->ff_out_wk && ctx->t_add;
}

/* helper: copy norm + FFN-bias weights to F32 (BF16 mode) */
static void norm_copies(wubumm_flowblock_t *ctx, int d, int inner) {
    ctx->n1w_f32 = (float*)malloc((size_t)d*sizeof(float));
    ctx->n1b_f32 = (float*)malloc((size_t)d*sizeof(float));
    ctx->n2w_f32 = (float*)malloc((size_t)d*sizeof(float));
    ctx->n2b_f32 = (float*)malloc((size_t)d*sizeof(float));
    ctx->fbin_f32 = (float*)malloc((size_t)2*inner*sizeof(float));
    ctx->fbout_f32 = (float*)malloc((size_t)d*sizeof(float));
    wubumm_bf16_to_f32_row(ctx->w.b.n1w, ctx->n1w_f32, d);
    wubumm_bf16_to_f32_row(ctx->w.b.n1b, ctx->n1b_f32, d);
    wubumm_bf16_to_f32_row(ctx->w.b.n2w, ctx->n2w_f32, d);
    wubumm_bf16_to_f32_row(ctx->w.b.n2b, ctx->n2b_f32, d);
    wubumm_bf16_to_f32_row(ctx->w.b.ff_in_bias, ctx->fbin_f32, 2*inner);
    wubumm_bf16_to_f32_row(ctx->w.b.ff_out_bias, ctx->fbout_f32, d);
}

wubumm_flowblock_t *wubumm_flowblock_init(
    int d, int inner, int n_heads, int n_kv_heads, int head_dim,
    int rotary_dim, int max_ctx,
    const float *to_q, const float *to_k, const float *to_v, const float *to_out,
    const float *ff_in, const float *ff_out,
    const float *ff_in_bias, const float *ff_out_bias,
    const float *norm1_w, const float *norm1_b,
    const float *norm2_w, const float *norm2_b,
    float *k_cache, float *v_cache)
{
    if (d<=0 || inner<=0 || n_heads<=0 || n_kv_heads<=0 || head_dim<=0 ||
        max_ctx<=0 || !to_q || !to_k || !to_v || !to_out || !ff_in || !ff_out ||
        !ff_in_bias || !ff_out_bias || !norm1_w || !norm2_w || !k_cache || !v_cache) return NULL;
    wubumm_flowblock_t *ctx = (wubumm_flowblock_t*)calloc(1,sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->bf16=0; ctx->rotary_dim=rotary_dim;
    ctx->w.f.to_q=to_q; ctx->w.f.to_k=to_k; ctx->w.f.to_v=to_v; ctx->w.f.to_out=to_out;
    ctx->w.f.ff_in=ff_in; ctx->w.f.ff_out=ff_out;
    ctx->w.f.ff_in_bias=ff_in_bias; ctx->w.f.ff_out_bias=ff_out_bias;
    ctx->w.f.n1w=norm1_w; ctx->w.f.n1b=norm1_b; ctx->w.f.n2w=norm2_w; ctx->w.f.n2b=norm2_b;
    if (!common_init(ctx, d, inner, n_heads, n_kv_heads, head_dim, max_ctx, k_cache, v_cache)) {
        wubumm_flowblock_close(ctx); return NULL;
    }
    return ctx;
}

wubumm_flowblock_t *wubumm_flowblock_init_bf16(
    int d, int inner, int n_heads, int n_kv_heads, int head_dim,
    int rotary_dim, int max_ctx,
    const uint16_t *to_q, const uint16_t *to_k, const uint16_t *to_v, const uint16_t *to_out,
    const uint16_t *ff_in, const uint16_t *ff_out,
    const uint16_t *ff_in_bias, const uint16_t *ff_out_bias,
    const uint16_t *norm1_w, const uint16_t *norm1_b,
    const uint16_t *norm2_w, const uint16_t *norm2_b,
    float *k_cache, float *v_cache)
{
    if (d<=0 || inner<=0 || n_heads<=0 || n_kv_heads<=0 || head_dim<=0 ||
        max_ctx<=0 || !to_q || !to_k || !to_v || !to_out || !ff_in || !ff_out ||
        !ff_in_bias || !ff_out_bias || !norm1_w || !norm2_w || !k_cache || !v_cache) return NULL;
    wubumm_flowblock_t *ctx = (wubumm_flowblock_t*)calloc(1,sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->bf16=1; ctx->rotary_dim=rotary_dim;
    ctx->w.b.to_q=to_q; ctx->w.b.to_k=to_k; ctx->w.b.to_v=to_v; ctx->w.b.to_out=to_out;
    ctx->w.b.ff_in=ff_in; ctx->w.b.ff_out=ff_out;
    ctx->w.b.ff_in_bias=ff_in_bias; ctx->w.b.ff_out_bias=ff_out_bias;
    ctx->w.b.n1w=norm1_w; ctx->w.b.n1b=norm1_b; ctx->w.b.n2w=norm2_w; ctx->w.b.n2b=norm2_b;
    if (!common_init(ctx, d, inner, n_heads, n_kv_heads, head_dim, max_ctx, k_cache, v_cache)) {
        wubumm_flowblock_close(ctx); return NULL;
    }
    norm_copies(ctx, d, inner);
    if (!ctx->n1w_f32 || !ctx->n1b_f32 || !ctx->n2w_f32 || !ctx->n2b_f32 ||
        !ctx->fbin_f32 || !ctx->fbout_f32) {
        wubumm_flowblock_close(ctx); return NULL;
    }
    return ctx;
}

/* LayerNorm with weight+bias (Qwen/DiT norm has bias too). */
static void layernorm(float *x, const float *w, const float *b, int d, float eps) {
    float mean=0, var=0;
    for (int i=0;i<d;i++) mean += x[i];
    mean /= d;
    for (int i=0;i<d;i++) { float t=x[i]-mean; var += t*t; }
    var /= d;
    float inv = 1.0f / sqrtf(var + eps);
    for (int i=0;i<d;i++) x[i] = (x[i]-mean)*inv*w[i] + (b?b[i]:0.0f);
}

void wubumm_flowblock_forward(wubumm_flowblock_t *ctx, float *x,
                              const float *t_emb, int time_dim, int pos)
{
    if (!ctx || !x || pos<0) return;
    int d = ctx->d, inner = ctx->inner, nh = ctx->n_heads, kv = ctx->n_kv_heads,
        hd = ctx->head_dim;

    /* residual + time embedding (proj to d happens externally; here t_emb is
     * already [d] pre-projected by the caller's time_embed. Add to residual). */
    float *residual = (float*)malloc((size_t)d*sizeof(float));
    if (!residual) return;
    memcpy(residual, x, (size_t)d*sizeof(float));
    if (t_emb && time_dim>0) { for (int i=0;i<d && i<time_dim;i++) residual[i] += t_emb[i]; }

    /* norm1 then attention */
    const float *n1w = ctx->bf16 ? ctx->n1w_f32 : ctx->w.f.n1w;
    const float *n1b = ctx->bf16 ? ctx->n1b_f32 : ctx->w.f.n1b;
    layernorm(x, n1w, n1b, d, 1e-5f);

    if (ctx->bf16) {
        wubumm_gemv_bf16_mt(ctx->w.b.to_q, x, ctx->q, (long)nh*hd, d);
        for (int h=0;h<kv;h++){
            wubumm_gemv_bf16(ctx->w.b.to_k+(size_t)h*hd*d, x, ctx->k, hd, d);
            wubumm_gemv_bf16(ctx->w.b.to_v+(size_t)h*hd*d, x, ctx->v, hd, d);
            wubumm_gqa_cache_kv(ctx->attn, h, pos, ctx->k, ctx->v);
        }
        wubumm_gqa_decode(ctx->attn, ctx->q, pos+1, ctx->attn_out);
        wubumm_gemv_bf16_mt(ctx->w.b.to_out, ctx->attn_out, x, d, (long)nh*hd);
    } else {
        wubumm_gemv_f32(ctx->w.f.to_q, x, ctx->q, (long)nh*hd, d);
        for (int h=0;h<kv;h++){
            wubumm_gemv_f32(ctx->w.f.to_k+(size_t)h*hd*d, x, ctx->k, hd, d);
            wubumm_gemv_f32(ctx->w.f.to_v+(size_t)h*hd*d, x, ctx->v, hd, d);
            wubumm_gqa_cache_kv(ctx->attn, h, pos, ctx->k, ctx->v);
        }
        wubumm_gqa_decode(ctx->attn, ctx->q, pos+1, ctx->attn_out);
        wubumm_gemv_f32(ctx->w.f.to_out, ctx->attn_out, x, d, (long)nh*hd);
    }
    for (int i=0;i<d;i++) x[i] += residual[i];

    /* norm2 then gated FFN (ff_in [2*inner,d]: gate=SiLU(first inner), up=second) */
    memcpy(residual, x, (size_t)d*sizeof(float));
    const float *n2w = ctx->bf16 ? ctx->n2w_f32 : ctx->w.f.n2w;
    const float *n2b = ctx->bf16 ? ctx->n2b_f32 : ctx->w.f.n2b;
    layernorm(x, n2w, n2b, d, 1e-5f);
    if (ctx->bf16) {
        wubumm_gemv_bf16_mt(ctx->w.b.ff_in, x, ctx->ff_gate, inner, d);         /* first inner rows = gate */
        wubumm_gemv_bf16_mt(ctx->w.b.ff_in + (size_t)inner*d, x, ctx->ff_up, inner, d); /* second = up */
        for (int i=0;i<inner;i++){ ctx->ff_gate[i] += ctx->fbin_f32[i]; ctx->ff_up[i] += ctx->fbin_f32[inner+i]; }
    } else {
        wubumm_gemv_f32(ctx->w.f.ff_in, x, ctx->ff_gate, inner, d);
        wubumm_gemv_f32(ctx->w.f.ff_in + (size_t)inner*d, x, ctx->ff_up, inner, d);
        for (int i=0;i<inner;i++){ ctx->ff_gate[i] += ctx->w.f.ff_in_bias[i]; ctx->ff_up[i] += ctx->w.f.ff_in_bias[inner+i]; }
    }
    for (int i=0;i<inner;i++) ctx->ff_gate[i] *= wubumm_silu_folded(ctx->ff_up[i]);
    if (ctx->bf16) {
        wubumm_gemv_bf16_mt(ctx->w.b.ff_out, ctx->ff_gate, x, d, inner);
        for (int i=0;i<d;i++) x[i] += ctx->fbout_f32[i];
    } else {
        wubumm_gemv_f32(ctx->w.f.ff_out, ctx->ff_gate, x, d, inner);
        for (int i=0;i<d;i++) x[i] += ctx->w.f.ff_out_bias[i];
    }
    for (int i=0;i<d;i++) x[i] += residual[i];
    free(residual);
}

void wubumm_flowblock_close(wubumm_flowblock_t *ctx)
{
    if (!ctx) return;
    wubumm_gqa_close(ctx->attn);
    free(ctx->q); free(ctx->attn_out); free(ctx->k); free(ctx->v);
    free(ctx->ff_gate); free(ctx->ff_up); free(ctx->ff_out_wk); free(ctx->t_add);
    free(ctx->n1w_f32); free(ctx->n1b_f32); free(ctx->n2w_f32); free(ctx->n2b_f32);
    free(ctx);
}
