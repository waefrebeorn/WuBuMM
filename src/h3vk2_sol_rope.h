/* h3vk2_sol_rope.h — Sol-H3 decoder rotary embedding (the head's positional basis).
 *
 * Reference: lakonlab/models/architectures/sol_h3/model.py::_rope. Everything below is copied from it:
 *   lt = (arange(T) + st) % BLOCK      ly = (arange(H) + s) % WINDOW      lx = (arange(W) + s) % WINDOW
 *   t  = (lt + 0.5) / TIME_NORM * 2 - 1
 *   hy = (ly + 0.5) / WINDOW * 2 - 1    wx = (lx + 0.5) / WINDOW * 2 - 1
 *   inv_freq = 1 / ROPE_THETA ** arange(0, 1, 6 / ROPE_DIM)        (8 values for ROPE_DIM=48)
 *   angles   = 2*pi * grid(3 axes) * inv_freq, flattened to ROPE_DIM/2 per token
 * Tokens are laid out (t, y, x) — the same order as the head's `features` rows.
 */
#ifndef H3VK2_SOL_ROPE_H
#define H3VK2_SOL_ROPE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define H3_SOL_BLOCK 5      /* BLOCK: latent frames per native Sol block */
#define H3_SOL_WINDOW 16    /* WINDOW: spatial window in tokens */
#define H3_SOL_TIME_NORM 5  /* TIME_NORM */
#define H3_SOL_ROPE_THETA 100.0f
#define H3_SOL_HEAD_DIM 64
#define H3_SOL_ROPE_DIM 48 /* int(HEAD_DIM * 0.75) */
#define H3_SOL_ROPE_HALF (H3_SOL_ROPE_DIM / 2)

typedef struct {
    int t, h, w;      /* token grid */
    int s, st;        /* spatial / temporal window shift (0,0 for even layers; 8,2 for odd) */
    float *cos;       /* t*h*w*ROPE_HALF */
    float *sin;       /* t*h*w*ROPE_HALF */
} h3vk2_sol_rope;

/* Returns NULL on a bad geometry or allocation failure. */
h3vk2_sol_rope *h3vk2_sol_rope_create(int t, int h, int w, int s, int st);
void h3vk2_sol_rope_destroy(h3vk2_sol_rope *r);

/* Apply the rotation in place to one token's head slice: x[0..H3_SOL_ROPE_HALF) and the second half
 * rotate against each other, matching _rotate_'s in-place float32 arithmetic. */
void h3vk2_sol_rope_apply(const h3vk2_sol_rope *r, int token, const int heads, const int head_dim,
                          float *x_heads);

#ifdef __cplusplus
}
#endif

#endif /* H3VK2_SOL_ROPE_H */
