/*
 * wubumm_flowblock.h — WuBuMM engine: MiniMax-Music3 flow-matching transformer
 * block (the 2.4B denoiser, in_channels=128, condition_dim=2048).
 *
 * DiT-style pre-norm block (from transformer/config.json + shard tensors):
 *   x  [condition_dim]
 *   t  [time_embed_dim] (Fourier time embedding, added to every block)
 *
 *   residual = x
 *   x = RMSNorm(x + t_proj)                (norm1)
 *   attn: to_q/to_k/to_v [d,d] -> GQA -> to_out [d,d]  (rotary_dim partial RoPE)
 *   x = residual + attn_out
 *   residual = x
 *   x = RMSNorm(x)                         (norm2)
 *   ff_in  [2*inner, d]  (gate = SiLU(w1), up = w2) -> elementwise
 *   ff_out [d, inner]
 *   x = residual + ff_out
 *
 * Uses the WuBuMM native kernels (AVX2 matmul/rmsnorm/folded-SiLU/GQA), F32
 * or BF16 weights. Self-contained, opaque struct.
 */
#ifndef WUBUMM_FLOWBLOCK_H
#define WUBUMM_FLOWBLOCK_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

typedef struct wubumm_flowblock wubumm_flowblock_t;

/* Create a flow block. F32 weights (caller-owned). Weight layout (row-major):
 *   to_q/to_k/to_v [d, d], to_out [d, d],
 *   ff_in [2*inner, d], ff_out [d, inner],
 *   ff_in_bias [2*inner] (gate+up bias), ff_out_bias [d],
 *   norm1_w/norm1_b/norm2_w/norm2_b [d]
 * k_cache/v_cache [n_kv_heads, max_ctx, head_dim]. */
wubumm_flowblock_t *wubumm_flowblock_init(
    int d, int inner, int n_heads, int n_kv_heads, int head_dim,
    int rotary_dim, int max_ctx,
    const float *to_q, const float *to_k, const float *to_v, const float *to_out,
    const float *ff_in, const float *ff_out,
    const float *ff_in_bias, const float *ff_out_bias,
    const float *norm1_w, const float *norm1_b,
    const float *norm2_w, const float *norm2_b,
    float *k_cache, float *v_cache);

/* BF16 weights variant (THE fast path). */
wubumm_flowblock_t *wubumm_flowblock_init_bf16(
    int d, int inner, int n_heads, int n_kv_heads, int head_dim,
    int rotary_dim, int max_ctx,
    const uint16_t *to_q, const uint16_t *to_k, const uint16_t *to_v, const uint16_t *to_out,
    const uint16_t *ff_in, const uint16_t *ff_out,
    const uint16_t *ff_in_bias, const uint16_t *ff_out_bias,
    const uint16_t *norm1_w, const uint16_t *norm1_b,
    const uint16_t *norm2_w, const uint16_t *norm2_b,
    float *k_cache, float *v_cache);

/* Forward one latent frame. x [d] in/out. t_emb [time_dim] added pre-norm1.
 * pos is the frame position (for KV cache + RoPE). */
void wubumm_flowblock_forward(wubumm_flowblock_t *ctx, float *x,
                              const float *t_emb, int time_dim, int pos);

void wubumm_flowblock_close(wubumm_flowblock_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_FLOWBLOCK_H */
