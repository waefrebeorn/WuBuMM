/* h3vk2_sol_rows.c — see h3vk2_sol_rows.h. Indices are built arithmetically (no tensor reshapes), but the
 * mapping is the one _partition/_window_rows/_global_rows performs: padded grid (Tp,Hp,Wp), window order
 * (batch, time window, row, col), slot order (t, y, x) inside a window. */
#include "h3vk2_sol_rows.h"

#include <stdlib.h>
#include <string.h>

#define SOL_BLOCK 5
#define SOL_WINDOW 16

static int ceil_div(int a, int b) { return (a + b - 1) / b; }

h3vk2_sol_rows *h3vk2_sol_rows_create(int B, int T, int H, int W, int S, int s, int st) {
    if (B <= 0 || T <= 0 || H <= 0 || W <= 0 || S <= 0) return NULL;
    if (s < 0 || st < 0) return NULL;

    h3vk2_sol_rows *r = (h3vk2_sol_rows *)calloc(1, sizeof(*r));
    if (!r) return NULL;
    r->B = B;
    r->T = T;
    r->H = H;
    r->W = W;
    r->S = S;
    r->s = s;
    r->st = st;
    r->nb = ceil_div(T, SOL_BLOCK);
    r->Tp = ceil_div(T + st, SOL_BLOCK) * SOL_BLOCK;
    r->Hp = ceil_div(H + s, SOL_WINDOW) * SOL_WINDOW;
    r->Wp = ceil_div(W + s, SOL_WINDOW) * SOL_WINDOW;
    r->nt = r->Tp / SOL_BLOCK;
    r->nh = r->Hp / SOL_WINDOW;
    r->nw = r->Wp / SOL_WINDOW;
    r->L = SOL_BLOCK * SOL_WINDOW * SOL_WINDOW;
    r->nwin = B * r->nt * r->nh * r->nw;
    r->N = B * T * H * W;

    const size_t keys = (size_t)r->nwin * (size_t)(r->L + 2 * S);
    r->q_rows = (int *)calloc((size_t)r->nwin * (size_t)r->L, sizeof(int));
    r->key_rows = (int *)calloc(keys, sizeof(int));
    r->key_valid = (unsigned char *)calloc(keys, 1);
    r->output_rows = (int *)calloc((size_t)r->N, sizeof(int));
    const size_t bw = (size_t)SOL_BLOCK * (size_t)H * (size_t)W;
    r->glob_rows = (int *)calloc((size_t)B * (size_t)r->nb * (bw + (size_t)S), sizeof(int));
    r->glob_valid = (unsigned char *)calloc((size_t)B * (size_t)r->nb * (bw + (size_t)S), 1);
    if (!r->q_rows || !r->key_rows || !r->key_valid || !r->output_rows || !r->glob_rows ||
        !r->glob_valid) {
        h3vk2_sol_rows_destroy(r);
        return NULL;
    }

    /* key rows carry the globals too, so their stride is L + 2S, not L */
    const size_t kwidth = (size_t)(r->L + 2 * S);

    /* token rows: one entry per (window, slot) plus the global tokens each window attends to */
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            const int pt = t + st;
            const int tw = pt / SOL_BLOCK;
            const int ltb = pt % SOL_BLOCK;
            for (int y = 0; y < H; y++) {
                const int py = y + s;
                const int wy = py / SOL_WINDOW;
                const int ly = py % SOL_WINDOW;
                for (int x = 0; x < W; x++) {
                    const int px = x + s;
                    const int wz = px / SOL_WINDOW;
                    const int lx = px % SOL_WINDOW;
                    const int w = ((b * r->nt + tw) * r->nh + wy) * r->nw + wz;
                    const int slot = ((ltb * SOL_WINDOW) + ly) * SOL_WINDOW + lx;
                    const int row = b * r->N + ((t * H) + y) * W + x;
                    r->q_rows[(size_t)w * (size_t)r->L + (size_t)slot] = row;
                    /* key rows carry the globals too, so their stride is L + 2S, not L */
                    const size_t kidx = (size_t)w * kwidth + (size_t)slot;
                    r->key_rows[kidx] = row;
                    r->key_valid[kidx] = 1;
                    /* the padded view is indexed in the window-row order, so this is the q_rows stride */
                    r->output_rows[row] = (int)((size_t)w * (size_t)r->L + (size_t)slot);
                }
            }
        }
    }

    /* global tokens per window: the native block of its first latent, then of its last latent */
    for (int b = 0; b < B; b++) {
        for (int j = 0; j < r->nt; j++) {
            int b0 = (j * SOL_BLOCK - st > 0 ? j * SOL_BLOCK - st : 0) / SOL_BLOCK;
            int last = (j + 1) * SOL_BLOCK - st;
            if (last > T) last = T;
            int b1 = (last - 1) / SOL_BLOCK;
            if (b1 < 0) b1 = 0;
            for (int wy = 0; wy < r->nh; wy++) {
                for (int wz = 0; wz < r->nw; wz++) {
                    const int w = ((b * r->nt + j) * r->nh + wy) * r->nw + wz;
                    for (int i = 0; i < S; i++) {
                        /* masked slots hold 0, matching masked_fill(~valid, 0) in the reference */
                        const size_t k0 = (size_t)w * kwidth + (size_t)r->L + (size_t)i;
                        r->key_rows[k0] = B * r->N + b * r->nb * S + b0 * S + i;
                        r->key_valid[k0] = 1;
                        const size_t k1 = k0 + (size_t)S;
                        r->key_rows[k1] = (b1 != b0) ? (B * r->N + b * r->nb * S + b1 * S + i) : 0;
                        r->key_valid[k1] = (b1 != b0) ? 1 : 0;
                    }
                }
            }
        }
    }

    /* global pass: every token of a native block (padding rows beyond N masked out), then its globals */
    const size_t rowlen = bw + (size_t)S;
    for (int b = 0; b < B; b++) {
        for (int blk = 0; blk < r->nb; blk++) {
            int *dst = r->glob_rows + (size_t)b * (size_t)r->nb * rowlen + (size_t)blk * rowlen;
            unsigned char *dv = r->glob_valid + (size_t)b * (size_t)r->nb * rowlen + (size_t)blk * rowlen;
            for (int k = 0; k < (int)bw; k++) {
                const int tok = blk * (int)bw + k;
                const int ok = tok < r->N;
                dst[k] = ok ? (b * r->N + tok) : 0;
                dv[k] = (unsigned char)ok;
            }
            for (int i = 0; i < S; i++) {
                dst[bw + (size_t)i] = B * r->N + b * r->nb * S + blk * S + i;
                dv[bw + (size_t)i] = 1;
            }
        }
    }
    return r;
}

void h3vk2_sol_rows_destroy(h3vk2_sol_rows *r) {
    if (!r) return;
    free(r->q_rows);
    free(r->key_rows);
    free(r->key_valid);
    free(r->output_rows);
    free(r->glob_rows);
    free(r->glob_valid);
    free(r);
}
