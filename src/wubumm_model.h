/*
 * wubumm_model.h — WuBuMM engine: full Qwen3 model forward (Music3 8B LLM).
 *
 * Chains all 36 Qwen3 blocks through the WuBuMM native kernels, with real
 * input embedding + lm_head. Produces next-token logits from our own engine
 * — no Python, no diffusers, no slow reference backend.
 *
 * Weights are loaded from the safetensors shards via wubumm_st into F32
 * buffers (caller-provided storage; ~34GB for the 8B model). This is the
 * full decode path: embed(x) -> 36x(block) -> RMSNorm -> lm_head -> logits.
 */
#ifndef WUBUMM_MODEL_H
#define WUBUMM_MODEL_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

typedef struct wubumm_model wubumm_model_t;

/* Model geometry (Music3 Qwen3): hidden, layers, q/kv heads, head_dim, ffn,
 * vocab. k_cache/v_cache are the caller's GQA KV caches [kv_heads, max_ctx, head_dim].
 * F32 weights: block_w is [layers][9] float* (F32 fast path via wubumm_qwen3_init). */
wubumm_model_t *wubumm_model_init(
    int hidden, int layers, int n_q_heads, int n_kv_heads, int head_dim,
    int ffn, int vocab, int max_ctx,
    const float **block_w,   /* [layers][9 weight ptrs] per-block weight array */
    const float *emb,        /* [vocab, hidden] input embedding */
    const float *final_norm, /* [hidden] final RMSNorm weight */
    const float *lm_head,    /* [vocab, hidden] output projection (may == emb) */
    float *k_cache, float *v_cache);

/* BF16 weights: block_w is [layers][9] uint16_t*, emb/final_norm/lm_head are
 * uint16_t* (BF16 storage, halved memory traffic — THE fast path). */
wubumm_model_t *wubumm_model_init_bf16(
    int hidden, int layers, int n_q_heads, int n_kv_heads, int head_dim,
    int ffn, int vocab, int max_ctx,
    const uint16_t **block_w,
    const uint16_t *emb,
    const uint16_t *final_norm,
    const uint16_t *lm_head,
    float *k_cache, float *v_cache);

/* Forward one token: x [hidden] in/out. pos is the token position. */
void wubumm_model_forward(wubumm_model_t *ctx, float *x, int pos);

/* Embedding lookup: copy embedding for token ID into x[hidden] */
void wubumm_model_embed(wubumm_model_t *ctx, float *x, int token_id);

/* After the last block: apply final norm + lm_head -> logits [vocab].
 * Reuses ctx's internal buffer (returns pointer into ctx, valid until next call). */
float *wubumm_model_logits(wubumm_model_t *ctx, const float *x);

void wubumm_model_close(wubumm_model_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_MODEL_H */
