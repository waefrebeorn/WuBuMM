/*
 * VSA-H3 GGML integration: patches minimax_h3.hpp attention to use sparse VSA
 * 
 * This file provides the C interface that wraps the VSA-H3 kernel
 * for use inside ggml_ext_attention_ext replacement.
 * 
 * Usage:
 *   1. At build time, set config.vsa_sparsity to enable VSA (0.0 = dense, 0.9 = 90% sparse)
 *   2. Replace the ggml_ext_attention_ext call in minimax_h3.hpp with vsa_attention
 *   3. The VSA kernel builds the block mask from coarse scores, then runs
 *      block-sparse attention (matching FastVideo's video_sparse_attn_h3.py)
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

/* Forward declaration */
#include "vsa_h3_kernel.h"

/* ── GGML tensor interface ────────────────────────────────────────── */

/*
 * VSA-aware attention for H3.
 * 
 * This function mirrors ggml_ext_attention_ext's signature but:
 *   1. Computes tile geometry from config
 *   2. Builds block mask via coarse scores
 *   3. Runs block-sparse attention instead of dense flash attention
 * 
 * Parameters match ggml_ext_attention_ext:
 *   q, k, v: [head_dim, num_heads, seq_len, batch] (ggml layout)
 *   n_head: number of attention heads
 *   mask: attention mask (NULL = no mask)
 *   causal: if true, apply causal masking
 *   flash: if true, use flash attention kernel
 *   scale: softmax scale (1/sqrt(head_dim))
 */
int vsa_attention(
    const float* q,     /* [head_dim, n_head, seq_len, batch] */
    const float* k,     /* [head_dim, n_head, seq_len, batch] */
    const float* v,     /* [head_dim, n_head, seq_len, batch] */
    float*       out,   /* [head_dim, n_head, seq_len, batch] */
    int64_t      n_head,
    int64_t      seq_len,
    int64_t      batch,
    float        scale,
    float        sparsity,  /* 0.0 = dense, 0.9 = 90% sparse */
    int64_t      cube_t,    /* 4 */
    int64_t      cube_h,    /* 4 */
    int64_t      cube_w     /* 4 */
);

/*
 * Build block-sparse mask from coarse scores.
 * 
 * In the full implementation, this is called at each attention layer
 * with the actual Q, K tensors. For now, we provide a generic API.
 */
int vsa_build_mask(
    const float* q,
    const float* k,
    int64_t      n_head,
    int64_t      seq_len,
    int64_t      batch,
    int64_t      hd,
    int64_t      cube_t,
    int64_t      cube_h,
    int64_t      cube_w,
    float        sparsity,
    uint8_t*     mask_out,  /* [n_tiles, n_tiles] per head */
    int64_t*     n_tiles_out
);