/*
 * wubumm_gqa.h — Grouped-Query Attention (GQA) for WuBuMM (MiniMax-Music3 Qwen3).
 *
 * Self-contained C11 module. Qwen3 uses GQA: n_q_heads query heads, n_kv_heads
 * key/value heads (n_q_heads is a multiple of n_kv_heads; each KV head is
 * shared by n_q_heads/n_kv_heads query heads).
 *
 * Single query step (decode) kernel:
 *   q [n_q_heads, head_dim] · K^T cache -> scores [n_q_heads, past_len]
 *   softmax -> weighted V -> out [n_q_heads, head_dim]
 *
 * AVX2+FMA dot-product attention. Optimized for the decode (1 token at a
 * time) case which dominates generation. Also provides a simple full-attention
 * helper for completeness.
 *
 * Matches Qwen3 self_attn structure: q/k/v projections produce per-head
 * tensors; RoPE applied externally (see wubumm_mmrope). Assumes head_dim is
 * the standard Qwen3 value (usually 128).
 */
#ifndef WUBUMM_GQA_H
#define WUBUMM_GQA_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_gqa wubumm_gqa_t;

/* Create a decode-mode GQA context.
 *   n_q_heads, n_kv_heads, head_dim: attention geometry.
 *   scale: attention scale (usually 1/sqrt(head_dim)).
 *   max_ctx: max KV cache positions.
 *   k_cache/v_cache: caller-owned [n_kv_heads, max_ctx, head_dim] contiguous.
 *                   CONTIGUOUS per (head, pos) — i.e. k_cache[h*max_ctx*d + p*d + i].
 */
wubumm_gqa_t *wubumm_gqa_init(int n_q_heads, int n_kv_heads, int head_dim,
                              float scale, int max_ctx,
                              float *k_cache, float *v_cache);

/* Append one key/value vector to the cache at position pos (for the given
 * KV head index). k/v are [head_dim]. Call before attending to pos. */
void wubumm_gqa_cache_kv(wubumm_gqa_t *ctx, int kv_head, int pos,
                         const float *k, const float *v);

/* Decode: given q [n_q_heads, head_dim], compute attention over cached
 * positions 0..past_len-1 -> out [n_q_heads, head_dim]. */
void wubumm_gqa_decode(const wubumm_gqa_t *ctx, const float *q,
                       int past_len, float *out);

/* Same as decode but out is written per-query-head contiguous [n_q_heads, head_dim]. */
void wubumm_gqa_close(wubumm_gqa_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_GQA_H */
