/*
 * wubumm_h3block.h — WuBuMM engine: MiniMax H3 transformer block.
 *
 * Matches diffusers MiniMaxH3TransformerBlock:
 *   AdaLN modulation: 6 params per (timestep, modality) pair
 *     shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
 *   Pre-norm self-attention with QK norm (RMSNorm per head)
 *   SwiGLU feed-forward
 *
 * Modality tags: 0=video, 1=text, 2=audio (MINIMAX_H3_MODALITY_NUM=3)
 * adaln_indices = timestep_indices * 3 + token_tags
 *
 * Pure C11, self-contained.
 */
#ifndef WUBUMM_H3BLOCK_H
#define WUBUMM_H3BLOCK_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

#define WUBUMM_H3_MODALITY_NUM 3

typedef struct wubumm_h3block wubumm_h3block_t;

/* Create an H3 transformer block.
 * Weights (caller-owned, row-major):
 *   to_q/to_k/to_v [inner_dim, hidden_size], to_out [hidden_size, inner_dim]
 *   norm_q_w/norm_k_w [head_dim] (RMSNorm weights)
 *   ff_w1 [ffn_dim, hidden_size], ff_w2 [hidden_size, ffn_dim], ff_wgate [ffn_dim, hidden_size]
 *   adaln_w [6*MODALITY*hidden_size, time_embed_dim], adaln_b [6*MODALITY*hidden_size]
 *   norm1_w/norm2_w [hidden_size] (pre-attn/pre-FFN RMSNorm)
 * inner_dim = heads * head_dim
 */
wubumm_h3block_t *wubumm_h3block_init(
    int hidden_size, int heads, int head_dim, int ffn_dim, int time_embed_dim,
    const float *to_q, const float *to_k, const float *to_v, const float *to_out,
    const float *norm_q_w, const float *norm_k_w,
    const float *ff_w1, const float *ff_w2, const float *ff_wgate,
    const float *adaln_w, const float *adaln_b,
    const float *norm1_w, const float *norm2_w);

/* Forward one block.
 * x [seq_len, hidden_size] in/out (modified in place).
 * temb [time_embed_dim] timestep embedding.
 * adaln_indices [seq_len] per-row index into the AdaLN table.
 * rotary_cos [seq_len, rotary_dim], rotary_sin [seq_len, rotary_dim].
 * rotary_dim = 2 * 3 * rope_freq_dim (channels that rotate per head).
 * scratch must be at least (seq_len * inner_dim * 4 + seq_len*seq_len*heads) floats. */
void wubumm_h3block_forward(wubumm_h3block_t *b, float *x,
                            const float *temb, const int *adaln_indices,
                            const float *rotary_cos, const float *rotary_sin,
                            int seq_len, int rotary_dim, float *scratch);

void wubumm_h3block_close(wubumm_h3block_t *b);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_H3BLOCK_H */
