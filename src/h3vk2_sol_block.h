/* h3vk2_sol_block.h — one Sol-H3 decoder layer, masked-SDPA (padded) path.
 *
 * Port of sol_h3/model.py::SolH3Block (and its _attention). Token rows and global-token rows live in one
 * row space: rows [0, N) are tokens, rows [N, N + B*nb*S) are the per-native-block global tokens. Window
 * and global attention both gather from that space with the row tables from h3vk2_sol_rows.h, exactly as
 * the reference does, and both apply the reference's key masks.
 *
 * The module is dimension-generic (dim, heads, dh) so it can be gated at reduced width and then run at the
 * checkpoint's 2048 = 32x64. dh must be 64 because the rotary table is defined on HEAD_DIM 64 / ROPE_DIM 48.
 */
#ifndef H3VK2_SOL_BLOCK_H
#define H3VK2_SOL_BLOCK_H

#include "h3vk2_sol_rope.h"
#include "h3vk2_sol_rows.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int dim, heads, dh, ffn;
    float eps; /* NORM_EPS, used by both RMSNorms (1e-5 in the checkpoint) */
} h3vk2_sol_cfg;

/* All matrices are the checkpoint's row-major nn.Linear layout: w[out][in], b[out]. */
typedef struct {
    const float *norm1, *norm2;   /* [dim] */
    const float *scale1, *scale2; /* [dim] */
    const float *qkv_w, *qkv_b;   /* [3*dim][dim] */
    const float *out_w, *out_b;   /* [dim][dim] */
    const float *w1, *w1_b;       /* [2*ffn][dim] */
    const float *w2, *w2_b;       /* [dim][ffn] */
} h3vk2_sol_w;

/* Optional stage capture; any field may be NULL. Sizes in comments. */
typedef struct {
    float *n1;     /* (N + Nglob) * dim      norm1(cat(tokens, globals))        */
    float *qkv;    /* (N + Nglob) * 3 * dim  to_qkv(n1)                          */
    float *q;      /* N * heads * dh         q after norm_q + rope, token rows    */
    float *o;      /* N * dim                 window attention output, token order */
    float *og;     /* Nglob * dim             global attention output             */
    float *x_attn; /* N * dim                 tokens after the attention residual */
} h3vk2_sol_trace;

/* x: [B,T,H,W,dim] in (t,y,x) order; g: [B,nb,S,dim]; rope and rows must be built for the same (s,st). */
int h3vk2_sol_block_forward(const h3vk2_sol_cfg *c, const h3vk2_sol_w *w, const float *x, const float *g,
                            const h3vk2_sol_rope *rope, const h3vk2_sol_rows *rows, float *out_x,
                            float *out_g, h3vk2_sol_trace *tr);

#ifdef __cplusplus
}
#endif

#endif /* H3VK2_SOL_BLOCK_H */
