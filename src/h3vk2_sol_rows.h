/* h3vk2_sol_rows.h — Sol-H3 decoder window/global row indices (the masked-SDPA path).
 *
 * Reference: sol_h3/model.py::_partition / _window_rows / _global_rows. `_padded()` selects this path
 * on any device that lacks FlashAttention (our sm_75 card), so this is the path the model actually
 * takes here; the packed varlen path is only reachable on SM80+ with fp16/bf16 attention.
 *
 * Windows are ordered (batch, temporal window, row, col); inside a window the order is (t, y, x) of the
 * padded grid. A window's keys are its own L = BLOCK*WINDOW*WINDOW rows followed by the S global tokens
 * of every native block the window overlaps: the block of its first latent, then of its last latent
 * (the second group is masked out when both latents fall in the same block).
 */
#ifndef H3VK2_SOL_ROWS_H
#define H3VK2_SOL_ROWS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int B, T, H, W, nb, S, s, st;
    int Tp, Hp, Wp, nt, nh, nw;
    int L;      /* BLOCK * WINDOW * WINDOW, i.e. rows per window */
    int nwin;   /* B * nt * nh * nw */
    int N;      /* B * T * H * W token rows */
    int *q_rows;            /* nwin * L  row index of each window slot (masked slots -> 0) */
    int *key_rows;          /* nwin * (L + 2S) token/global row index (masked slots -> 0) */
    unsigned char *key_valid; /* nwin * (L + 2S) */
    int *output_rows;       /* N: for each token in (t,y,x) order, its slot in the window-row order */
    /* global-token pass: keys of the (B, nb, S) global rows */
    int *glob_rows;         /* B * nb * (BLOCK*H*W + S) */
    unsigned char *glob_valid;
} h3vk2_sol_rows;

/* Returns NULL if the geometry is invalid or allocation fails. */
h3vk2_sol_rows *h3vk2_sol_rows_create(int B, int T, int H, int W, int S, int s, int st);
void h3vk2_sol_rows_destroy(h3vk2_sol_rows *r);

#ifdef __cplusplus
}
#endif

#endif /* H3VK2_SOL_ROWS_H */
