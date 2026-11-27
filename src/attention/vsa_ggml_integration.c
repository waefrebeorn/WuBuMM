/*
 * VSA-H3 GGML Integration
 * Bridges our C11 VSA kernel to ggml tensor format used in stable-diffusion.cpp
 *
 * ggml tensor layout for attention: [head_dim, num_heads, seq_len, batch]
 * Our VSA kernel expects: [batch, num_heads, seq_len, head_dim]
 * This module handles the transposition.
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include "vsa_h3_kernel.h"

/* ggml tensor forward decl (opaque to us) */
struct ggml_tensor;
struct ggml_context;
struct ggml_backend;

/*
 * vsa_attention_ggml: Drop-in replacement for ggml_ext_attention_ext
 * when VSA mode is enabled.
 *
 * Matches the signature pattern of ggml_ext_attention_ext:
 *   ctx: ggml context
 *   backend: compute backend
 *   q, k, v: ggml tensors [head_dim, num_heads, seq_len, batch]
 *   n_head: number of attention heads
 *   mask: attention mask (NULL for VSA)
 *   is_causal: causal masking flag
 *   is_flash: flash attention flag
 *   scale: softmax scale (1/sqrt(head_dim))
 *   sparsity: VSA sparsity (0.0 = dense, 0.9 = 90% sparse)
 *   tile_t, tile_h, tile_w: VSA tile shape
 *
 * Returns: output ggml tensor [head_dim, num_heads, seq_len, batch]
 */

/* We need to access ggml tensor data. Since we can't include ggml.h here,
 * we use the public API pattern. In the actual build, this would be:
 *   float* q_data = (float*)q->data;
 *   int64_t seq = q->ne[2];
 *   int64_t batch = q->ne[3];
 *   int64_t heads = q->ne[1];
 *   int64_t head_dim = q->ne[0];
 */

/* For now, provide the raw C function that takes float pointers.
 * The actual ggml_tensor wrapper goes in the patched header.
 */

int vsa_attention_forward_f32(
    const float* q_data,  /* [head_dim, heads, seq, batch] ggml layout */
    const float* k_data,
    const float* v_data,
    float*       out_data, /* [head_dim, heads, seq, batch] ggml layout */
    int64_t      head_dim,
    int64_t      heads,
    int64_t      seq,
    int64_t      batch,
    float        scale,
    float        sparsity,
    int64_t      tile_t,
    int64_t      tile_h,
    int64_t      tile_w
) {
    /* Step 1: Transpose ggml layout [D, H, S, B] → our layout [B, H, S, D] */
    int64_t n_total = batch * heads * seq * head_dim;
    float* Q = (float*)calloc(n_total, sizeof(float));
    float* K = (float*)calloc(n_total, sizeof(float));
    float* V = (float*)calloc(n_total, sizeof(float));
    float* O = (float*)calloc(n_total, sizeof(float));
    
    if (!Q || !K || !V || !O) {
        free(Q); free(K); free(V); free(O);
        return -1;
    }
    
    /* Transpose: ggml [D,H,S,B] → [B,H,S,D] */
    for (int64_t b = 0; b < batch; b++) {
        for (int64_t h = 0; h < heads; h++) {
            for (int64_t s = 0; s < seq; s++) {
                for (int64_t d = 0; d < head_dim; d++) {
                    /* ggml index: d * (H*S*B) + h * (S*B) + s * B + b */
                    int64_t ggml_idx = h * (seq * batch) + s * batch + b;
                    ggml_idx += d * (heads * seq * batch);
                    /* our index: b * (H*S*D) + h * (S*D) + s * D + d */
                    int64_t our_idx = b * (heads * seq * head_dim) 
                                    + h * (seq * head_dim) 
                                    + s * head_dim + d;
                    Q[our_idx] = q_data[ggml_idx];
                    K[our_idx] = k_data[ggml_idx];
                    V[our_idx] = v_data[ggml_idx];
                }
            }
        }
    }
    
    /* Step 2: Setup VSA config */
    vsa_config_t cfg = {
        .tile_size = tile_t * tile_h * tile_w,
        .cube_t = tile_t,
        .cube_h = tile_h,
        .cube_w = tile_w,
        .num_heads = heads,
        .head_dim = head_dim,
        .seq_len = seq,
        .batch_size = batch,
        .sparsity = sparsity,
        .scale = scale,
        .top_k_cubes = 0  /* computed in init */
    };
    
    vsa_state_t state;
    if (vsa_init(&state, &cfg) != 0) {
        free(Q); free(K); free(V); free(O);
        return -1;
    }
    
    /* Step 3: Run VSA kernel */
    int rc = vsa_forward(&state, Q, K, V, O, seq, batch);
    
    /* Step 4: Transpose back [B,H,S,D] → [D,H,S,B] */
    if (rc == 0) {
        for (int64_t b = 0; b < batch; b++) {
            for (int64_t h = 0; h < heads; h++) {
                for (int64_t s = 0; s < seq; s++) {
                    for (int64_t d = 0; d < head_dim; d++) {
                        int64_t ggml_idx = d * (heads * seq * batch) 
                                         + h * (seq * batch) 
                                         + s * batch + b;
                        int64_t our_idx = b * (heads * seq * head_dim) 
                                        + h * (seq * head_dim) 
                                        + s * head_dim + d;
                        out_data[ggml_idx] = O[our_idx];
                    }
                }
            }
        }
    }
    
    vsa_free(&state);
    free(Q); free(K); free(V); free(O);
    
    return rc;
}

/*
 * Dense attention fallback (when sparsity = 0.0).
 * Simple flash-style attention without VSA overhead.
 * Used for prefix layers or when VSA is disabled.
 */
int dense_attention_forward_f32(
    const float* q_data,
    const float* k_data,
    const float* v_data,
    float*       out_data,
    int64_t      head_dim,
    int64_t      heads,
    int64_t      seq,
    int64_t      batch,
    float        scale
) {
    /* Transpose ggml → [B,H,S,D] */
    int64_t n_total = batch * heads * seq * head_dim;
    float* Q = (float*)calloc(n_total, sizeof(float));
    float* K = (float*)calloc(n_total, sizeof(float));
    float* V = (float*)calloc(n_total, sizeof(float));
    float* O = (float*)calloc(n_total, sizeof(float));
    
    if (!Q || !K || !V || !O) {
        free(Q); free(K); free(V); free(O);
        return -1;
    }
    
    for (int64_t b = 0; b < batch; b++) {
        for (int64_t h = 0; h < heads; h++) {
            for (int64_t s = 0; s < seq; s++) {
                for (int64_t d = 0; d < head_dim; d++) {
                    int64_t ggml_idx = d * (heads * seq * batch) 
                                     + h * (seq * batch) + s * batch + b;
                    int64_t our_idx = b * (heads * seq * head_dim) 
                                    + h * (seq * head_dim) + s * head_dim + d;
                    Q[our_idx] = q_data[ggml_idx];
                    K[our_idx] = k_data[ggml_idx];
                    V[our_idx] = v_data[ggml_idx];
                }
            }
        }
    }
    
    /* Dense attention per head per batch */
    for (int64_t b = 0; b < batch; b++) {
        for (int64_t h = 0; h < heads; h++) {
            const float* Qh = Q + (b * heads + h) * seq * head_dim;
            const float* Kh = K + (b * heads + h) * seq * head_dim;
            const float* Vh = V + (b * heads + h) * seq * head_dim;
            float*       Oh = O + (b * heads + h) * seq * head_dim;
            
            for (int64_t i = 0; i < seq; i++) {
                /* Compute scores */
                float* scores = (float*)calloc(seq, sizeof(float));
                for (int64_t j = 0; j < seq; j++) {
                    float s = 0.0f;
                    for (int64_t d = 0; d < head_dim; d++) {
                        s += Qh[i * head_dim + d] * Kh[j * head_dim + d];
                    }
                    scores[j] = s * scale;
                }
                
                /* Softmax */
                float max_val = -1e30f;
                for (int64_t j = 0; j < seq; j++) if (scores[j] > max_val) max_val = scores[j];
                float sum = 0.0f;
                for (int64_t j = 0; j < seq; j++) { scores[j] = expf(scores[j] - max_val); sum += scores[j]; }
                float inv = 1.0f / (sum > 0.0f ? sum : 1.0f);
                for (int64_t j = 0; j < seq; j++) scores[j] *= inv;
                
                /* Weighted sum of V */
                for (int64_t d = 0; d < head_dim; d++) Oh[i * head_dim + d] = 0.0f;
                for (int64_t j = 0; j < seq; j++) {
                    float w = scores[j];
                    for (int64_t d = 0; d < head_dim; d++) {
                        Oh[i * head_dim + d] += w * Vh[j * head_dim + d];
                    }
                }
                
                free(scores);
            }
        }
    }
    
    /* Transpose back */
    for (int64_t b = 0; b < batch; b++) {
        for (int64_t h = 0; h < heads; h++) {
            for (int64_t s = 0; s < seq; s++) {
                for (int64_t d = 0; d < head_dim; d++) {
                    int64_t ggml_idx = d * (heads * seq * batch) 
                                     + h * (seq * batch) + s * batch + b;
                    int64_t our_idx = b * (heads * seq * head_dim) 
                                    + h * (seq * head_dim) + s * head_dim + d;
                    out_data[ggml_idx] = O[our_idx];
                }
            }
        }
    }
    
    free(Q); free(K); free(V); free(O);
    return 0;
}
