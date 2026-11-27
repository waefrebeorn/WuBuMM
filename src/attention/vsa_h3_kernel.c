/*
 * VSA-H3: Video Sparse Attention kernel for MiniMax H3
 * Ported from FastVideo (hao-ai-lab/FastVideo, arxiv 2505.13389)
 * 
 * ACTUAL ALGORITHM (from video_sparse_attn_h3.py):
 * 
 * 1. TILE the sequence: prefix tokens get 1 token/tile, video tokens get
 *    (4,4,4)=64 token tiles (or (4,8,8)=256 for CuTe path)
 * 
 * 2. POOL each tile: mean-pool Q and K within each tile → [B, H, n_tiles, D]
 * 
 * 3. COARSE SCORES: tile-to-tile attention = matmul(Q_pooled, K_pooled^T) / sqrt(D)
 *    → [B, H, n_tiles, n_tiles] score matrix
 * 
 * 4. BUILD BLOCK MASK:
 *    - Prefix tiles are ALWAYS selected (exempt=True default)
 *    - Video tiles: Top-K by score, where K = (1 - sparsity) * num_video_tiles
 *    - Non-prefix queries (video) attend to: all prefix tiles + top-K video tiles
 *    - Prefix queries attend to: everything (dense)
 * 
 * 5. BLOCK-SPARSE ATTENTION: Use mask to run sparse attention
 *    - 64-token tiles → native Triton kernel (BHSD layout)
 *    - 256-token tiles → FA4 CuTe kernel (BSHD layout)
 * 
 * 6. GATE COMPRESS (optional): If trained gate exists, add dense-over-pooled
 *    compression branch: out += gate * softmax(scores) @ V_pooled
 * 
 * Key insight: The mask is a [B, H, n_tiles, n_tiles] bool tensor.
 * Each row (query tile) selects which key tiles to attend to.
 * Prefix rows = all True. Video rows = prefix True + top-K True.
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <float.h>
#include <assert.h>

#include "vsa_h3_kernel.h"

/* ── Internal helpers ─────────────────────────────────────────────── */

static inline int64_t div_up(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

static inline float dot_f32(const float* a, const float* b, int64_t n) {
    float s = 0.0f;
    for (int64_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static inline void softmax_f32(float* x, int64_t n) {
    float max_val = -FLT_MAX;
    for (int64_t i = 0; i < n; i++) if (x[i] > max_val) max_val = x[i];
    float sum = 0.0f;
    for (int64_t i = 0; i < n; i++) { x[i] = expf(x[i] - max_val); sum += x[i]; }
    float inv = 1.0f / (sum > 0.0f ? sum : 1.0f);
    for (int64_t i = 0; i < n; i++) x[i] *= inv;
}

/* Compute top-K: number of tiles to keep for given sparsity */
static int32_t compute_topk(float sparsity, int64_t num_blocks) {
    int64_t k = (int64_t)ceilf((1.0f - sparsity) * (float)num_blocks);
    if (k < 1) k = 1;
    if (k > num_blocks) k = num_blocks;
    return (int32_t)k;
}

/* Pool tokens within each tile via mean pooling.
 * Input:  [seq_len_padded, head_dim] (tiled/padded layout)
 * Output: [n_tiles, head_dim]
 * tile_sizes[i] = number of valid tokens in tile i
 */
static void pool_tiles(
    const float* tok,       /* [seq_padded, head_dim] */
    float*       pools,     /* [n_tiles, head_dim] */
    const int32_t* tile_sizes, /* [n_tiles] */
    int64_t      n_tiles,
    int64_t      tile_elems,
    int64_t      head_dim
) {
    for (int64_t t = 0; t < n_tiles; t++) {
        float* out = pools + t * head_dim;
        memset(out, 0, head_dim * sizeof(float));
        int64_t valid = tile_sizes[t];
        if (valid <= 0) continue;
        const float* in = tok + t * tile_elems * head_dim;
        for (int64_t i = 0; i < valid; i++) {
            for (int64_t d = 0; d < head_dim; d++) out[d] += in[i * head_dim + d];
        }
        float inv = 1.0f / (float)valid;
        for (int64_t d = 0; d < head_dim; d++) out[d] *= inv;
    }
}

/* Build the block-sparse mask.
 * 
 * mask[b, h, qi, kj] = True if query tile qi should attend to key tile kj
 * 
 * Rules:
 *   - Prefix query tiles (qi < num_prefix_tiles): attend to ALL key tiles (dense)
 *   - Video query tiles: attend to ALL prefix key tiles + top-K video key tiles
 *   - Top-K selected by coarse_scores per query head
 *
 * coarse_scores: [n_tiles, n_tiles] (already scaled Q_pooled @ K_pooled^T)
 * mask: [n_tiles, n_tiles] bool output
 */
static void build_block_mask(
    const float* coarse_scores,  /* [n_tiles, n_tiles] */
    uint8_t*     mask,           /* [n_tiles, n_tiles] bool output */
    int64_t      n_tiles,
    int64_t      num_prefix_tiles,
    int64_t      num_video_tiles,
    int32_t      top_k,
    int          exempt           /* prefix keys always selected */
) {
    memset(mask, 0, n_tiles * n_tiles * sizeof(uint8_t));
    
    for (int64_t qi = 0; qi < n_tiles; qi++) {
        uint8_t* mask_row = mask + qi * n_tiles;
        
        if (qi < num_prefix_tiles) {
            /* Prefix query: attend to everything */
            for (int64_t kj = 0; kj < n_tiles; kj++) {
                mask_row[kj] = 1;
            }
        } else {
            /* Video query: always attend to prefix keys */
            for (int64_t kj = 0; kj < num_prefix_tiles; kj++) {
                mask_row[kj] = 1;
            }
            
            if (exempt) {
                /* Exempt mode: video keys compete for top-K */
                /* Collect scores for video keys only */
                int64_t video_start = num_prefix_tiles;
                int64_t video_count = num_video_tiles;
                
                /* Find top-K video key tiles by score */
                int64_t* used = (int64_t*)calloc(video_count, sizeof(int64_t));
                for (int32_t k = 0; k < top_k && k < (int32_t)video_count; k++) {
                    float best = -FLT_MAX;
                    int64_t best_idx = -1;
                    for (int64_t j = 0; j < video_count; j++) {
                        if (used[j]) continue;
                        float s = coarse_scores[qi * n_tiles + video_start + j];
                        if (s > best) { best = s; best_idx = j; }
                    }
                    if (best_idx >= 0) {
                        mask_row[num_prefix_tiles + best_idx] = 1;
                        used[best_idx] = 1;
                    }
                }
                free(used);
            } else {
                /* Compete mode: all keys compete for top-K */
                int64_t* used = (int64_t*)calloc(n_tiles, sizeof(int64_t));
                for (int32_t k = 0; k < top_k && k < (int32_t)n_tiles; k++) {
                    float best = -FLT_MAX;
                    int64_t best_idx = -1;
                    for (int64_t j = 0; j < n_tiles; j++) {
                        if (used[j]) continue;
                        float s = coarse_scores[qi * n_tiles + j];
                        if (s > best) { best = s; best_idx = j; }
                    }
                    if (best_idx >= 0) {
                        mask_row[best_idx] = 1;
                        used[best_idx] = 1;
                    }
                }
                free(used);
            }
        }
    }
}

/* Block-sparse attention using the mask.
 * 
 * For each query token, attends only to key tokens where mask[query_tile, key_tile] = 1.
 * 
 * q, k, v: [seq_padded, head_dim] (tiled layout)
 * out:      [seq_padded, head_dim]
 * mask:     [n_tiles, n_tiles]
 * tile_sizes: [n_tiles] valid tokens per tile
 */
static void block_sparse_attn(
    const float* q,
    const float* k,
    const float* v,
    float*       out,
    const uint8_t* mask,
    const int32_t* tile_sizes,
    int64_t      seq_padded,
    int64_t      n_tiles,
    int64_t      tile_elems,
    int64_t      head_dim,
    float        scale
) {
    for (int64_t qi = 0; qi < seq_padded; qi++) {
        int64_t q_tile = qi / tile_elems;
        int64_t q_offset = qi % tile_elems;
        
        /* Skip pad tokens */
        if (q_offset >= tile_sizes[q_tile]) {
            memset(out + qi * head_dim, 0, head_dim * sizeof(float));
            continue;
        }
        
        const float* q_vec = q + qi * head_dim;
        float* o_vec = out + qi * head_dim;
        
        /* Compute scores over ALL valid key tokens in selected tiles */
        /* First pass: count selected tokens for allocation */
        int64_t selected_count = 0;
        for (int64_t k_tile = 0; k_tile < n_tiles; k_tile++) {
            if (!mask[q_tile * n_tiles + k_tile]) continue;
            selected_count += tile_sizes[k_tile];
        }
        
        if (selected_count == 0) {
            memset(o_vec, 0, head_dim * sizeof(float));
            continue;
        }
        
        float* scores = (float*)calloc(selected_count, sizeof(float));
        int64_t* key_map = (int64_t*)calloc(selected_count, sizeof(int64_t));
        
        /* Second pass: compute scores */
        int64_t idx = 0;
        for (int64_t k_tile = 0; k_tile < n_tiles; k_tile++) {
            if (!mask[q_tile * n_tiles + k_tile]) continue;
            for (int64_t t = 0; t < tile_sizes[k_tile]; t++) {
                int64_t ki = k_tile * tile_elems + t;
                scores[idx] = dot_f32(q_vec, k + ki * head_dim, head_dim) * scale;
                key_map[idx] = ki;
                idx++;
            }
        }
        
        /* Softmax */
        softmax_f32(scores, selected_count);
        
        /* Weighted sum of V */
        memset(o_vec, 0, head_dim * sizeof(float));
        for (int64_t i = 0; i < selected_count; i++) {
            const float* v_vec = v + key_map[i] * head_dim;
            float w = scores[i];
            for (int64_t d = 0; d < head_dim; d++) o_vec[d] += w * v_vec[d];
        }
        
        free(scores);
        free(key_map);
    }
}

/* ── Init / Free ──────────────────────────────────────────────────── */

int vsa_init(vsa_state_t* state, const vsa_config_t* config) {
    memset(state, 0, sizeof(*state));
    state->config = *config;
    
    int64_t tile_elems = config->cube_t * config->cube_h * config->cube_w;
    int64_t n_tiles = div_up(config->seq_len, tile_elems);
    int32_t top_k = compute_topk(config->sparsity, n_tiles);
    state->config.top_k_cubes = top_k;
    
    int64_t hd = config->head_dim;
    int64_t nh = config->num_heads;
    int64_t bs = config->batch_size;
    int64_t seq = config->seq_len;
    int64_t seq_padded = n_tiles * tile_elems;
    
    /* Coarse stage buffers */
    state->coarse_q     = (float*)calloc(n_tiles * nh * hd, sizeof(float));
    state->coarse_k     = (float*)calloc(n_tiles * nh * hd, sizeof(float));
    state->coarse_scores = (float*)calloc(n_tiles * n_tiles * nh, sizeof(float));
    state->top_k_indices = (int32_t*)calloc(top_k, sizeof(int32_t));
    
    /* Fine stage buffers */
    state->sparse_attn_output = (float*)calloc(bs * nh * seq_padded * hd, sizeof(float));
    state->block_sparse_indices = (int32_t*)calloc(top_k * n_tiles, sizeof(int32_t));
    
    /* QKV buffers (tiled layout) */
    state->q_buf = (float*)calloc(bs * nh * seq_padded * hd, sizeof(float));
    state->k_buf = (float*)calloc(bs * nh * seq_padded * hd, sizeof(float));
    state->v_buf = (float*)calloc(bs * nh * seq_padded * hd, sizeof(float));
    
    /* Gate (initialized to 0.0 for H3 base = no compression branch) */
    state->coarse_gate = (float*)calloc(nh, sizeof(float));
    
    return 0;
}

void vsa_free(vsa_state_t* state) {
    free(state->coarse_q);
    free(state->coarse_k);
    free(state->coarse_scores);
    free(state->top_k_indices);
    free(state->sparse_attn_output);
    free(state->block_sparse_indices);
    free(state->q_buf);
    free(state->k_buf);
    free(state->v_buf);
    free(state->coarse_gate);
    memset(state, 0, sizeof(*state));
}

/* ── CPU Reference Forward ────────────────────────────────────────── */

/*
 * Full VSA-H3 forward matching the Python implementation.
 * 
 * Q, K, V: [batch, num_heads, seq_len, head_dim] (standard layout)
 * O:        [batch, num_heads, seq_len, head_dim]
 * 
 * Steps:
 *   1. Compute tile geometry (prefix tiles + video tiles)
 *   2. Pool Q,K per tile → [B, H, n_tiles, D]
 *   3. Coarse scores = Q_pooled @ K_pooled^T / sqrt(D)
 *   4. Build block mask (prefix always, video top-K)
 *   5. Block-sparse attention per head per batch
 *   6. (Optional) gate compress branch
 */

int vsa_forward_ref(
    const vsa_config_t* cfg,
    const float* Q,
    const float* K,
    const float* V,
    float*       O,
    int64_t      seq_len,
    int64_t      batch
) {
    int64_t hd = cfg->head_dim;
    int64_t nh = cfg->num_heads;
    int64_t tile_elems = cfg->cube_t * cfg->cube_h * cfg->cube_w;
    int64_t n_tiles = div_up(seq_len, tile_elems);
    int64_t seq_padded = n_tiles * tile_elems;
    float scale = cfg->scale;
    
    /* For simplicity: 1 prefix tile per token, rest video tiles.
     * In real H3: prefix = text + condition keyframes + audio.
     * Here we treat first 1/4 of sequence as prefix (text), rest as video.
     */
    int64_t num_prefix_tokens = seq_len / 4;  /* placeholder: text portion */
    int64_t num_prefix_tiles = div_up(num_prefix_tokens, tile_elems);
    if (num_prefix_tiles < 1) num_prefix_tiles = 0;
    int64_t num_video_tiles = n_tiles - num_prefix_tiles;
    int32_t top_k = compute_topk(cfg->sparsity, num_video_tiles);
    
    /* Compute tile sizes (valid tokens per tile) */
    int32_t* tile_sizes = (int32_t*)calloc(n_tiles, sizeof(int32_t));
    for (int64_t t = 0; t < n_tiles; t++) {
        int64_t start = t * tile_elems;
        int64_t end = start + tile_elems;
        if (end > seq_len) end = seq_len;
        tile_sizes[t] = (int32_t)(end - start);
    }
    
    /* Per-head, per-batch computation */
    for (int64_t b = 0; b < batch; b++) {
        for (int64_t h = 0; h < nh; h++) {
            const float* Qh = Q + ((b * nh + h) * seq_len * hd);
            const float* Kh = K + ((b * nh + h) * seq_len * hd);
            const float* Vh = V + ((b * nh + h) * seq_len * hd);
            float*       Oh = O + ((b * nh + h) * seq_len * hd);
            
            /* ── Step 1: Pool Q, K into tiles ──────────────────── */
            float* q_pooled = (float*)calloc(n_tiles * hd, sizeof(float));
            float* k_pooled = (float*)calloc(n_tiles * hd, sizeof(float));
            
            pool_tiles(Qh, q_pooled, tile_sizes, n_tiles, tile_elems, hd);
            pool_tiles(Kh, k_pooled, tile_sizes, n_tiles, tile_elems, hd);
            
            /* ── Step 2: Coarse scores = Q_pooled @ K_pooled^T ─── */
            /* scores[i, j] = dot(q_pooled[i], k_pooled[j]) * scale */
            float* scores = (float*)calloc(n_tiles * n_tiles, sizeof(float));
            for (int64_t i = 0; i < n_tiles; i++) {
                for (int64_t j = 0; j < n_tiles; j++) {
                    scores[i * n_tiles + j] = 
                        dot_f32(q_pooled + i * hd, k_pooled + j * hd, hd) * scale;
                }
            }
            
            /* ── Step 3: Build block mask ───────────────────────── */
            uint8_t* mask = (uint8_t*)calloc(n_tiles * n_tiles, sizeof(uint8_t));
            build_block_mask(scores, mask, n_tiles, num_prefix_tiles, num_video_tiles,
                           top_k, 1);  /* exempt=1: prefix always selected */
            
            /* ── Step 4: Block-sparse attention ─────────────────── */
            /* q, k, v are already in standard layout [seq, hd] */
            /* block_sparse_attn expects tiled layout, but with tile_elems
             * matching our standard sequential layout, we can use it directly
             * since the mask handles tile selection */
            block_sparse_attn(Qh, Kh, Vh, Oh, mask, tile_sizes,
                            seq_padded, n_tiles, tile_elems, hd, scale);
            
            /* ── Step 5: Zero pad output beyond seq_len ─────────── */
            for (int64_t i = seq_len; i < seq_padded; i++) {
                memset(Oh + i * hd, 0, hd * sizeof(float));
            }
            
            free(q_pooled);
            free(k_pooled);
            free(scores);
            free(mask);
        }
    }
    
    free(tile_sizes);
    return 0;
}

/* ── Vulkan dispatch (stub) ───────────────────────────────────────── */

int vsa_forward_vulkan(
    vsa_state_t* state,
    const float* Q,
    const float* K,
    const float* V,
    float*       O,
    int64_t      seq_len,
    int64_t      batch
) {
    /* TODO: Vulkan compute shader dispatch */
    return vsa_forward_ref(&state->config, Q, K, V, O, seq_len, batch);
}

/* ── Convenience wrapper ──────────────────────────────────────────── */

int vsa_forward(
    vsa_state_t* state,
    const float* Q,
    const float* K,
    const float* V,
    float*       O,
    int64_t      seq_len,
    int64_t      batch
) {
    return vsa_forward_vulkan(state, Q, K, V, O, seq_len, batch);
}
