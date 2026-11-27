/*
 * wubumm_h3block_vsa.h — H3 transformer block with VSA sparse attention backend.
 *
 * Same API as wubumm_h3block.h, but replaces the O(seq²) dense attention
 * with our C11 VSA-H3 kernel (90% sparsity, tile-64, two-stage).
 *
 * Drop-in replacement: include this instead of wubumm_h3block.h
 * and link with vsa_h3_kernel.o.
 *
 * C11, self-contained, opaque struct.
 */
#ifndef WUBUMM_H3BLOCK_VSA_H
#define WUBUMM_H3BLOCK_VSA_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

typedef struct wubumm_h3block_vsa wubumm_h3block_vsa_t;

/* Create an H3 block with VSA sparse attention.
 * Weight layout IDENTICAL to wubumm_h3block_init:
 *   to_q/to_k/to_v [inner_dim, hidden_size], to_out [hidden_size, inner_dim]
 *   norm_q_w/norm_k_w [head_dim]
 *   ff_w1 [ffn_dim, hidden_size], ff_w2 [hidden_size, ffn_dim], ff_wgate [ffn_dim, hidden_size]
 *   adaln_w [6*MODALITY*hidden_size, time_embed_dim], adaln_b [6*MODALITY*hidden_size]
 *   norm1_w/norm2_w [hidden_size]
 *
 * vsa_tile_size:    sparse attention tile (default 64)
 * vsa_sparsity:     target sparsity 0.0-1.0 (default 0.9)
 */
wubumm_h3block_vsa_t *wubumm_h3block_vsa_init(
    int hidden_size, int heads, int head_dim, int ffn_dim, int time_embed_dim,
    const float *to_q, const float *to_k, const float *to_v, const float *to_out,
    const float *norm_q_w, const float *norm_k_w,
    const float *ff_w1, const float *ff_w2, const float *ff_wgate,
    const float *adaln_w, const float *adaln_b,
    const float *norm1_w, const float *norm2_w,
    int vsa_tile_size, float vsa_sparsity);

/* Forward one block. Same signature as wubumm_h3block_forward. */
void wubumm_h3block_vsa_forward(wubumm_h3block_vsa_t *b, float *x,
                                const float *temb, const int *adaln_indices,
                                const float *rotary_cos, const float *rotary_sin,
                                int seq_len, int rotary_dim, float *scratch);

/* Update weight pointers without reallocating VSA state.
 * Call this instead of init+close when switching blocks. */
void wubumm_h3block_vsa_reweight(wubumm_h3block_vsa_t *b,
    const float *to_q, const float *to_k, const float *to_v, const float *to_out,
    const float *norm_q_w, const float *norm_k_w,
    const float *ff_w1, const float *ff_w2, const float *ff_wgate,
    const float *adaln_w, const float *adaln_b,
    const float *norm1_w, const float *norm2_w);

void wubumm_h3block_vsa_close(wubumm_h3block_vsa_t *b);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_H3BLOCK_VSA_H */
