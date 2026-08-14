/*
 * wubumm_qwen3.h — WuBuMM engine: Qwen3 transformer block forward (Music3 8B LLM).
 *
 * The core compute unit of the MiniMax-Music3 language model. Uses ONLY the
 * WuBuMM native kernels (AVX2 matmul, RMSNorm, GQA, folded SiLU) — no external
 * deps, no Python, no slow reference backend.
 *
 * Qwen3 block (from config: hidden 4096, 32 q / 8 kv heads, head_dim 128,
 * FFN 12288, SiLU-gated):
 *   1. RMSNorm(x) -> qkv proj -> GQA self-attn -> residual
 *   2. RMSNorm(x) -> FFN (SiLU(w1)+w3)·w2  -> residual
 *
 * Weights layout (row-major, caller-owned):
 *   wq [hidden, q_heads*head_dim], wk [hidden, kv_heads*head_dim],
 *   wo [q_heads*head_dim, hidden], wv [hidden, kv_heads*head_dim]
 *   ffn_w1/w3 [hidden, ffn], ffn_w2 [ffn, hidden]
 */
#ifndef WUBUMM_QWEN3_H
#define WUBUMM_QWEN3_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_qwen3 wubumm_qwen3_t;

/* Create a Qwen3 block. All weight pointers are caller-owned (no copy/free).
 * k_cache/v_cache are the caller's GQA KV caches [kv_heads, max_ctx, head_dim].
 * max_ctx must match max_position_embeddings.
 *
 * Two weight encodings:
 *   - F32 (wq..ffn_w2 are float*): use wubumm_qwen3_init()
 *   - BF16 (wq..ffn_w2 are uint16_t*): use wubumm_qwen3_init_bf16() — halves
 *     memory traffic, uses the threaded BF16 gemv. THE fast path. */
wubumm_qwen3_t *wubumm_qwen3_init(
    int hidden, int n_q_heads, int n_kv_heads, int head_dim, int ffn,
    int max_ctx,
    const float *wq, const float *wk, const float *wv, const float *wo,
    const float *ffn_w1, const float *ffn_w3, const float *ffn_w2,
    const float *norm1_w, const float *norm2_w,
    float *k_cache, float *v_cache);

wubumm_qwen3_t *wubumm_qwen3_init_bf16(
    int hidden, int n_q_heads, int n_kv_heads, int head_dim, int ffn,
    int max_ctx,
    const uint16_t *wq, const uint16_t *wk, const uint16_t *wv, const uint16_t *wo,
    const uint16_t *ffn_w1, const uint16_t *ffn_w3, const uint16_t *ffn_w2,
    const uint16_t *norm1_w, const uint16_t *norm2_w,
    float *k_cache, float *v_cache);

/* Forward one decode step. x [hidden] in/out (in-place residual).
 * pos is the current token position (for KV append). */
void wubumm_qwen3_forward(wubumm_qwen3_t *ctx, float *x, int pos);

void wubumm_qwen3_close(wubumm_qwen3_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_QWEN3_H */
