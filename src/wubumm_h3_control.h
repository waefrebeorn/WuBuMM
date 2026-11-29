/* MiniMax H3 Fun ControlNet Union 2.0 — control branch loader.
 *
 * The branch is a 10-block parallel transformer that reuses the SAME dimensions as the main H3 model
 * (hidden 5376, attn 7168 = 56x128, ffn 14336, adaLN input 2688). It injects into main layers
 * 0,5,10,...,45 through zero-gated projections scaled by control_context_scale.
 *
 * The one failure this file exists to prevent is documented upstream: loading a v1 config (5 blocks)
 * against the 2.0 checkpoint builds half the branch, and load_state_dict(strict=False) silently drops
 * control_blocks.5..9, producing wrong output with no error. Here that is a hard load failure.
 */
#ifndef WUBUMM_H3_CONTROL_H
#define WUBUMM_H3_CONTROL_H

#include <stdint.h>
#include "wubumm_safetensors.h"

#define H3_CTRL_BLOCKS   10
#define H3_CTRL_HIDDEN   5376
#define H3_CTRL_ATTN     7168    /* 56 heads x 128 */
#define H3_CTRL_HEAD_DIM 128
#define H3_CTRL_FFN      14336
#define H3_CTRL_ADALN_IN 2688
#define H3_CTRL_IN_DIM   49      /* latent(24) + masked latent(24) + mask(1) */
#define H3_CTRL_PATCH    4       /* patch_size (1,2,2) */
#define H3_CTRL_PROJ_IN  196     /* 49 * 4 — matches control_proj_in [5376,196] on the Hub */
#define H3_CTRL_MAIN_STEP 5      /* inject every 5th of the 50 main blocks */

typedef struct {
    float *w;                 /* [rows*cols], row-major */
    float *b;                 /* may be NULL: the FF is bias-free upstream */
    int rows, cols;
} h3_ctrl_lin;

typedef struct {
    float *norm1;             /* [5376]       RMSNorm weight */
    h3_ctrl_lin adaln;        /* [18*5376, 2688] */
    h3_ctrl_lin to_q, to_k, to_v, to_out;
    float *norm_q, *norm_k;   /* [128]        per-head QK RMSNorm weights */
    float *norm2;             /* [5376] */
    h3_ctrl_lin ff_in;        /* [28672, 5376] fused gate+up (SwiGLU) */
    h3_ctrl_lin ff_out;       /* [5376, 14336] */
    h3_ctrl_lin after_proj;   /* [5376, 5376] zero-gated skip into the main block */
} h3_ctrl_block;

typedef struct {
    h3_ctrl_lin proj_in;      /* [5376, 196] */
    h3_ctrl_lin before_proj;  /* [5376, 5376] block-0 entry only */
    h3_ctrl_block blocks[H3_CTRL_BLOCKS];
    int main_layer[H3_CTRL_BLOCKS];  /* 0,5,10,...,45 */
    int loaded;
} h3_control_t;

/* Loads the control branch. Returns 0 on success, -1 on failure with `err` filled.
 * Fails hard (not silently) when the checkpoint does not hold exactly H3_CTRL_BLOCKS blocks. */
int  h3_control_load(h3_control_t *ctl, wubumm_st_t *st, char *err, int errlen);
void h3_control_free(h3_control_t *ctl);

/* Forward pass. Returns -1 and does nothing until the reference comparison is green; the whole point
 * is that an unimplemented path cannot be mistaken for a working one. */
int  h3_control_forward(const h3_control_t *ctl, const float *ctrl_latent, int n_tokens,
                        const float *t_emb, float context_scale, float *out);

/* Injection targets, for the main-path caller. */
const int *h3_control_main_layers(void);

#endif /* WUBUMM_H3_CONTROL_H */
