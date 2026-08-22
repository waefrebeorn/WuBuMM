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
 *     memory traffic, uses the threaded BF16 gemv. THE fast path.
 *   - Qwen3 (needs QK-norm + RoPE): use wubumm_qwen3_init_ex() with q_norm/k_norm
 *     weights; legacy init() skips norm/rope (for non-Qwen blocks). */
wubumm_qwen3_t *wubumm_qwen3_init(
    int hidden, int n_q_heads, int n_kv_heads, int head_dim, int ffn,
    int max_ctx,
    const float *wq, const float *wk, const float *wv, const float *wo,
    const float *ffn_w1, const float *ffn_w3, const float *ffn_w2,
    const float *norm1_w, const float *norm2_w,
    float *k_cache, float *v_cache);

/* Qwen3 init WITH q_norm/k_norm (per-head RMSNorm weights [heads*head_dim]) + RoPE.
 * Pass q_norm_w/k_norm_w = the self_attn_{q,k}_norm weights; rope_base = 10000.0f. */
wubumm_qwen3_t *wubumm_qwen3_init_ex(
    int hidden, int n_q_heads, int n_kv_heads, int head_dim, int ffn,
    int max_ctx,
    const float *wq, const float *wk, const float *wv, const float *wo,
    const float *ffn_w1, const float *ffn_w3, const float *ffn_w2,
    const float *norm1_w, const float *norm2_w,
    const float *q_norm_w, const float *k_norm_w, float rope_base,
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

/* GPU-acceleration view: lets wubumm_qwen3_gpu.c read a block's geometry and
 * weight pointers WITHOUT exposing the opaque struct body. wq..n2 / q_norm /
 * k_norm are float* when bf16==0, uint16_t* when bf16==1. The GPU file uploads
 * them to device arenas (BF16 -> F32 dequant, matching the proven flow path). */
typedef struct {
    int hidden, n_q_heads, n_kv_heads, head_dim, ffn, bf16;
    float rope_base; int has_qk_norm;
    const void *wq, *wk, *wv, *wo;
    const void *w1, *w3, *w2;
    const void *n1, *n2;
    const void *q_norm, *k_norm;   /* per-head RMSNorm weights (heads*head_dim) */
    float *k_cache, *v_cache;     /* caller GQA KV caches [kv_heads, max_ctx, head_dim] */
} wubumm_qwen3_wview_t;
void wubumm_qwen3_get_view(wubumm_qwen3_t *ctx, wubumm_qwen3_wview_t *v);

/* GPU-accelerated block forward. Enabled via wubumm_qwen3_gpu_enable(); routes
 * through wubumm_qwen3_forward() (CPU) when GPU is unavailable. Uses a caller
 * GPU context (wubumm_qwen3_gpu_set_gpu) so the model layer can share one. */
void wubumm_qwen3_gpu_enable(void);
int  wubumm_qwen3_gpu_enabled(void);
void wubumm_qwen3_gpu_set_gpu(void *g);
void wubumm_qwen3_forward_gpu(wubumm_qwen3_t *ctx, float *x, int pos);

void wubumm_qwen3_close(wubumm_qwen3_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_QWEN3_H */
