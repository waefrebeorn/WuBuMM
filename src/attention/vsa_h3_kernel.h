#ifndef WUBU_VSA_H3_KERNEL_H
#define WUBU_VSA_H3_KERNEL_H

/*
 * VSA-H3: Video Sparse Attention kernel for MiniMax H3
 * Ported from FastVideo CUDA (arxiv 2505.13389)
 * 
 * Architecture: Two-stage hierarchical sparse attention
 *   Stage 1 (Coarse): Cube pooling → cube-to-cube dense attention → Top-K selection
 *   Stage 2 (Fine): Token-level attention only inside selected cubes (block-sparse FA)
 * 
 * Key params (from FastH3 inference config):
 *   tile_size = 64
 *   sparsity = 0.90 (90% of cubes skipped)
 *   cube_shape = (4,4,4) tokens per cube
 *   attention_backend = VIDEO_SPARSE_ATTN_H3
 * 
 * Hardware target: Turing 8GB (Vulkan compute)
 * Weight streaming: System RAM → GPU per layer
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── VSA Configuration ────────────────────────────────────────────── */
typedef struct {
    int64_t tile_size;          /* 64 — tokens per tile/cube */
    int64_t cube_t;             /* 4 — temporal tokens per cube */
    int64_t cube_h;             /* 4 — height tokens per cube */
    int64_t cube_w;             /* 4 — width tokens per cube */
    int64_t num_heads;          /* 56 — H3 attention heads */
    int64_t head_dim;           /* 128 — per-head dimension */
    int64_t seq_len;            /* runtime: total sequence length */
    int64_t batch_size;         /* runtime: batch size */
    float   sparsity;           /* 0.90 — fraction of cubes skipped */
    float   scale;              /* 1/sqrt(head_dim) = 1/sqrt(128) */
    int32_t top_k_cubes;        /* number of cubes selected in coarse stage */
} vsa_config_t;

/* ── Cube metadata (computed by coarse stage) ─────────────────────── */
typedef struct {
    int32_t cube_index;         /* global cube index */
    float   score;              /* attention mass score from coarse stage */
    int32_t token_offset;       /* start token in flattened sequence */
    int32_t num_tokens;         /* actual tokens in this cube (≤ tile_size) */
} vsa_cube_meta_t;

/* ── VSA kernel state ─────────────────────────────────────────────── */
typedef struct {
    vsa_config_t config;
    
    /* Coarse stage buffers */
    float*  coarse_q;           /* [num_cubes, num_heads, head_dim] — pooled Q */
    float*  coarse_k;           /* [num_cubes, num_heads, head_dim] — pooled K */
    float*  coarse_scores;      /* [num_cubes, num_cubes, num_heads] — cube-to-cube attn */
    int32_t* top_k_indices;     /* [top_k_cubes] — selected cube indices */
    
    /* Fine stage buffers */
    float*  sparse_attn_output; /* [batch, num_heads, seq_len, head_dim] */
    int32_t* block_sparse_indices; /* block indices for FA-style kernel */
    
    /* Intermediate */
    float*  q_buf;              /* [batch, heads, seq, hd] — full Q */
    float*  k_buf;              /* [batch, heads, seq, hd] — full K */
    float*  v_buf;              /* [batch, heads, seq, hd] — full V */
    
    /* Gate weights (learned, from LoRA) */
    float*  coarse_gate;        /* [num_heads] — per-head gate for coarse output */
} vsa_state_t;

/* ── API ──────────────────────────────────────────────────────────── */

/** Initialize VSA state from config */
int vsa_init(vsa_state_t* state, const vsa_config_t* config);

/** Free all allocated buffers */
void vsa_free(vsa_state_t* state);

/** 
 * Forward pass: VSA-H3 sparse attention
 * 
 * Input:  Q, K, V tensors [batch, num_heads, seq_len, head_dim]
 * Output: O tensor [batch, num_heads, seq_len, head_dim]
 * 
 * Algorithm:
 *   1. Pool Q,K into cubes (4x4x4 token averaging)
 *   2. Coarse attention: cube-to-cube dense attention on pooled repr
 *   3. Top-K selection: select top-K cubes by attention mass
 *   4. Fine attention: token-level attention only within selected cubes
 *   5. Combine: output = gate * coarse_out + (1-gate) * fine_out
 */
int vsa_forward(
    vsa_state_t* state,
    const float* Q,     /* [batch, heads, seq, hd] */
    const float* K,     /* [batch, heads, seq, hd] */
    const float* V,     /* [batch, heads, seq, hd] */
    float*       O,     /* [batch, heads, seq, hd] output */
    int64_t      seq_len,
    int64_t      batch
);

/** 
 * CPU reference implementation (for parity testing)
 * Matches CUDA kernel output within float tolerance
 */
int vsa_forward_ref(
    const vsa_config_t* config,
    const float* Q,
    const float* K,
    const float* V,
    float*       O,
    int64_t      seq_len,
    int64_t      batch
);

/** 
 * Vulkan compute shader dispatch (GPU path)
 * Falls back to CPU if Vulkan unavailable
 */
int vsa_forward_vulkan(
    vsa_state_t* state,
    const float* Q,
    const float* K,
    const float* V,
    float*       O,
    int64_t      seq_len,
    int64_t      batch
);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_VSA_H3_KERNEL_H */
