/* h3vk2_sol_head.h — the whole SolH3DWDHead: feature expansion, the decoder layers, final norm and the
 * one-frame / four-frame pixel projections.
 *
 * Port of SolH3DWDHead.forward/decode/_project_pixels (sol_h3.py) on the masked-SDPA branch. Latent frame 0
 * must start a native 5-latent block; each full chunk of 5 latents yields 1 + 4*4 = 17 frames because
 * `first_frame_proj_out` predicts PATCH_T - FRAMES_TO_TRIM = 1 frame and `proj_out` predicts 4 per latent.
 */
#ifndef H3VK2_SOL_HEAD_H
#define H3VK2_SOL_HEAD_H

#include "h3vk2_sol_block.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int dim, heads, dh, ffn;
    int nblocks;
    int t, h, w;      /* latent grid: t frames, h x w source patches */
    int in_ch;        /* hidden size feeding feature_expand (5376 in the checkpoint) */
    int eh, ew;       /* spatial expansion = src_h / PATCH (2 with 32x32 source patches) */
    int block_index_base; /* absolute index of blocks[0], i.e. 24 - nblocks; decides the shift parity */
    float eps;
} h3vk2_sol_head_cfg;

typedef struct {
    const float *fe_w, *fe_b;   /* [dim*eh*ew][in_ch] */
    const float *registers;     /* [4][dim]  (S = NUM_REGISTER_TOKENS + 1 with a zero class token) */
    const h3vk2_sol_w *blocks;  /* [nblocks] */
    const float *norm_w, *norm_b; /* final LayerNorm, [dim] */
    const float *proj_w, *proj_b;       /* [3*4*256][dim] */
    const float *first_w, *first_b;     /* [3*1*256][dim] */
} h3vk2_sol_head_w;

/* features: [t*h*w][in_ch] in (t,y,x) order. out_pixels must hold at least
 * frames * 3 * (16*h*eh) * (16*w*ew) floats; the frame count is returned in *out_frames. */
int h3vk2_sol_head_forward(const h3vk2_sol_head_cfg *c, const h3vk2_sol_head_w *w, const float *features,
                           float *out_pixels, int *out_frames);

/* Number of pixel frames a decode of `t` latents produces (1 + 4*(t-1) inside every 5-latent chunk). */
int h3vk2_sol_head_frames(int t);

#ifdef __cplusplus
}
#endif

#endif /* H3VK2_SOL_HEAD_H */
