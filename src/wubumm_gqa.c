/*
 * wubumm_gqa.c — Grouped-Query Attention (GQA) for WuBuMM (MiniMax-Music3 Qwen3).
 *
 * Self-contained C11. Decode-mode GQA with AVX2 dot-product scoring.
 * Each query head h attends to KV head h / (n_q_heads/n_kv_heads).
 * Scale applied to scores before softmax; softmax done in float.
 */
#include "wubumm_gqa.h"

#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif

struct wubumm_gqa {
    int n_q_heads;
    int n_kv_heads;
    int head_dim;
    float scale;
    int max_ctx;
    float *k_cache;   /* [n_kv_heads, max_ctx, head_dim] */
    float *v_cache;   /* [n_kv_heads, max_ctx, head_dim] */
    float *scores;    /* workspace [max_ctx] */
};

wubumm_gqa_t *wubumm_gqa_init(int n_q_heads, int n_kv_heads, int head_dim,
                              float scale, int max_ctx,
                              float *k_cache, float *v_cache)
{
    if (n_q_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_ctx <= 0)
        return NULL;
    if (n_q_heads % n_kv_heads != 0) return NULL;   /* GQA invariant */
    if (!k_cache || !v_cache) return NULL;

    wubumm_gqa_t *ctx = (wubumm_gqa_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->n_q_heads = n_q_heads;
    ctx->n_kv_heads = n_kv_heads;
    ctx->head_dim = head_dim;
    ctx->scale = scale;
    ctx->max_ctx = max_ctx;
    ctx->k_cache = k_cache;
    ctx->v_cache = v_cache;
    ctx->scores = (float *)malloc((size_t)max_ctx * sizeof(float));
    if (!ctx->scores) { free(ctx); return NULL; }
    return ctx;
}

void wubumm_gqa_cache_kv(wubumm_gqa_t *ctx, int kv_head, int pos,
                         const float *k, const float *v)
{
    if (!ctx || kv_head < 0 || kv_head >= ctx->n_kv_heads || pos < 0 ||
        pos >= ctx->max_ctx || !k || !v) return;
    size_t base = ((size_t)kv_head * ctx->max_ctx + pos) * (size_t)ctx->head_dim;
    memcpy(ctx->k_cache + base, k, (size_t)ctx->head_dim * sizeof(float));
    memcpy(ctx->v_cache + base, v, (size_t)ctx->head_dim * sizeof(float));
}

static float dot_avx2(const float *a, const float *b, int n)
{
    float sum = 0.0f;
    int i = 0;
#ifdef __AVX2__
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 av = _mm256_loadu_ps(a + i);
        __m256 bv = _mm256_loadu_ps(b + i);
        acc = _mm256_fmadd_ps(av, bv, acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    sum = _mm_cvtss_f32(s);
#endif
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

void wubumm_gqa_decode(const wubumm_gqa_t *ctx, const float *q,
                       int past_len, float *out)
{
    if (!ctx || !q || !out || past_len <= 0 || past_len > ctx->max_ctx) return;

    int n_q = ctx->n_q_heads;
    int n_kv = ctx->n_kv_heads;
    int hd = ctx->head_dim;
    int heads_per_kv = n_q / n_kv;

    for (int h = 0; h < n_q; h++) {
        int kvh = h / heads_per_kv;
        const float *qhead = q + (size_t)h * hd;
        float *outhead = out + (size_t)h * hd;

        /* 1. scores[0..past_len) = scale * qhead · k_cache[kvh][pos] */
        float max_s = -INFINITY;
        for (int p = 0; p < past_len; p++) {
            const float *kvec = ctx->k_cache + ((size_t)kvh * ctx->max_ctx + p) * hd;
            float s = dot_avx2(qhead, kvec, hd) * ctx->scale;
            ctx->scores[p] = s;
            if (s > max_s) max_s = s;
        }

        /* 2. softmax (subtract max for stability) */
        float sum = 0.0f;
        for (int p = 0; p < past_len; p++) {
            float e = expf(ctx->scores[p] - max_s);
            ctx->scores[p] = e;
            sum += e;
        }
        float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        for (int p = 0; p < past_len; p++) ctx->scores[p] *= inv;

        /* 3. out = sum_p score[p] * v_cache[kvh][p] */
        memset(outhead, 0, (size_t)hd * sizeof(float));
        for (int p = 0; p < past_len; p++) {
            float w = ctx->scores[p];
            const float *vvec = ctx->v_cache + ((size_t)kvh * ctx->max_ctx + p) * hd;
            for (int i = 0; i < hd; i++) outhead[i] += w * vvec[i];
        }
    }
}

void wubumm_gqa_close(wubumm_gqa_t *ctx)
{
    if (!ctx) return;
    free(ctx->scores);
    free(ctx);
}
