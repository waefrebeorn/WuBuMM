/* h3vk2_dwd_norm_out.h — the DWD output norm of a LakonLab DWD adapter on MiniMax H3.
 *
 * Reference: ComfyUI-piFlow/modules/architectures/minimax_h3_dwd.py:18-28
 *
 *     class MiniMaxH3DWDNormOut:            # affine-free LayerNorm, modulated
 *         linear = Linear(t_dim, 2 * hidden)
 *         def forward(x, t_emb, row):
 *             scale, shift = linear(silu(t_emb)).chunk(2, dim=-1)
 *             return layer_norm(x, eps).mul(1 + scale[row]).add(shift[row])
 *
 * The whole-wrapper composition (minimax_h3_dwd.py:43-51) is:
 *
 *     hidden_rows -> dwd_norm_out(h, t_emb, row) -> h3vk2_sol_head_forward ->
 *     pixels in [-1,1] -> (p + 1) * 0.5 -> (F, H, W, 3)
 *
 * `row` is the model's modulation row for the video segment: the reference computes
 * `row = mod_row // 3` where mod rows are `timestep * 3 + tag` (minimax_h3_dwd.py:47).
 *
 * This is deliberately separate from h3vk2_sol_head: the head is the Sol-H3 decoder tail and is
 * already gated at cos 1.0; the norm-out is the thin wrapper the adapter's checkpoint adds on top
 * (`dwd_norm_out.linear.weight`, F16 [2*hidden, t_dim], t_dim = 8 in the 2-step adapter).
 */
#ifndef H3VK2_DWD_NORM_OUT_H
#define H3VK2_DWD_NORM_OUT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int   hidden;    /* 5376 in the checkpoint */
    int   t_dim;     /* 8 in the checkpoint */
    float eps;       /* the model's final_layer.norm.eps */
} h3vk2_dwd_norm_out_cfg;

/* Weights are the checkpoint's nn.Linear layout: w[out][in] (out = 2*hidden), b[out].
 * Both buffers are borrowed; the caller owns them. */
typedef struct {
    const float *linear_w;
    const float *linear_b;
} h3vk2_dwd_norm_out_w;

/* Number of floats the modulation table holds: extra_rows * 2 * hidden.
 * The table is computed once per sampling run, from the same t_emb and row indices the denoiser
 * uses, so the per-step decode is a gather rather than a matmul. */
typedef struct h3vk2_dwd_norm_out h3vk2_dwd_norm_out;

/* Build the modulation table. `t_emb` is [n_rows][t_dim], row-major; `n_rows` is the number of
 * modulation rows (timestep*3+tag in the reference). Returns NULL on bad args or allocation
 * failure; the caller frees with h3vk2_dwd_norm_out_free(). */
h3vk2_dwd_norm_out *h3vk2_dwd_norm_out_build(const h3vk2_dwd_norm_out_cfg *cfg,
                                             const h3vk2_dwd_norm_out_w *w,
                                             const float *t_emb, int n_rows);

void h3vk2_dwd_norm_out_free(h3vk2_dwd_norm_out *o);

/* Apply to `rows` rows of `hidden` floats each, in place.
 *   x[i] = layer_norm(x[i]) * (1 + scale[row]) + shift[row]
 * Returns 0 on success, -1 if row is out of range. */
int h3vk2_dwd_norm_out_apply(const h3vk2_dwd_norm_out *o, float *x, int rows, int row);

/* Exposed for the gate: the reference's (scale, shift) for one row, written into the given
 * buffers of `hidden` floats each. Useful to diff against a torch reference without running
 * the full head. */
int h3vk2_dwd_norm_out_modulation(const h3vk2_dwd_norm_out *o, int row,
                                  float *scale_out, float *shift_out);

#ifdef __cplusplus
}
#endif
#endif /* H3VK2_DWD_NORM_OUT_H */
