/*
 * wubumm_flowmodel.h — WuBuMM engine: FULL MiniMax Music3 flow-matching
 * transformer (2.4B denoiser), sequence-level, 36 blocks.
 *
 * Matches diffusers MiniMaxMusic3Transformer1DModel forward. F32 + BF16.
 *
 * DESIGN: structural weights (preprocess, time_embed, proj_in, proj_out,
 * postprocess) are ALWAYS F32. Only per-block Q/K/V/out/FFN weights use
 * BF16 (the 9 GB), loaded as uint16 and fed to wubumm_gemv_bf16_mt.
 */
#ifndef WUBUMM_FLOWMODEL_H
#define WUBUMM_FLOWMODEL_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

typedef struct wubumm_flowmodel wubumm_flowmodel_t;

/* Full struct definition (needed by GPU implementation) */
struct wubumm_flowmodel {
    /* geometry */
    int in_channels, cond, d, layers, heads, head_dim, ff_inner, rotary_dim;
    int max_len;
    int bf16;

    /* structural weights — ALWAYS F32 */
    const float *pre_conv;      /* [concat,concat]  (concat = 2*ic+cond) */
    const float *proj_in;       /* [d,concat] */
    const float *time_proj;     /* [fourier/2, 1] */
    const float *time_w1, *time_b1, *time_w2, *time_b2; /* time_embed */
    const float *proj_out;      /* [in_channels, d] */
    const float *post_conv;     /* [in_channels, in_channels] */

    /* per-block weights — F32 or BF16 depending on bf16 flag */
    union {
        struct {
            const float **blk;   /* [layers][6]: to_q,to_k,to_v,to_out,ff_in,ff_out */
            const float **norms; /* [layers][4]: n1w,n1b,n2w,n2b */
            const float **fbias; /* [layers][2]: ff_in_bias,ff_out_bias */
        } f;
        struct {
            const uint16_t **blk;
            const uint16_t **norms;
            const uint16_t **fbias;
        } b;
    } w;

    /* workspaces */
    float *x, *q, *k, *v;        /* [max_len, d] */
    float *scores;               /* [heads, max_len, max_len] */
    float *ff_gate, *ff_up;      /* [ff_inner] */
    float *res;                  /* [max_len, d] */
    int len;
};

/* Create the full flow transformer. F32 weights (caller-owned).
 * Geometry from transformer/config.json: in_channels=128, cond=2048, d=2048,
 * layers=36, heads=32, head_dim=64, ff_inner=8192, rotary_dim=32.
 * concat = 2*in_channels + cond = 2304.
 * pre_conv [concat,concat], proj_in [d,concat], time_proj [128],
 * time_w1 [d,256], time_b1 [d], time_w2 [d,d], time_b2 [d],
 * proj_out [in_channels,d], post_conv [in_channels,in_channels].
 * blk  [layers][6]: to_q,to_k,to_v,to_out,ff_in,ff_out (each [d,d] or [2*inner,d]).
 * norms[layers][4]: n1w,n1b,n2w,n2b [d].
 * fbias[layers][2]: ff_in_bias [2*inner], ff_out_bias [d]. */
wubumm_flowmodel_t *wubumm_flowmodel_init(
    int in_channels, int cond, int d, int layers, int heads, int head_dim,
    int ff_inner, int rotary_dim, int max_len,
    const float *pre_conv, const float *proj_in,
    const float *time_w1, const float *time_b1,
    const float *time_w2, const float *time_b2, const float *time_proj,
    const float *proj_out, const float *post_conv,
    const float **blk, const float **norms, const float **fbias);

/* BF16 variant: structural weights still F32; block weights as uint16. */
wubumm_flowmodel_t *wubumm_flowmodel_init_bf16(
    int in_channels, int cond, int d, int layers, int heads, int head_dim,
    int ff_inner, int rotary_dim, int max_len,
    const float *pre_conv, const float *proj_in,
    const float *time_w1, const float *time_b1,
    const float *time_w2, const float *time_b2, const float *time_proj,
    const float *proj_out, const float *post_conv,
    const uint16_t **blk, const uint16_t **norms, const uint16_t **fbias);

/* Forward one denoise step. latent [in_channels, len] (column-major:
 * latent[c*len+t]) in/out; condition [cond, len] (frame-aligned conditioning).
 * timestep in [0,1] (0=noise, 1=data). Predicts flow velocity, same shape. */
void wubumm_flowmodel_forward(wubumm_flowmodel_t *m, float *latent,
                              const float *condition, float timestep);

/* CPU implementation (for fallback) */
void wubumm_flowmodel_forward_cpu(wubumm_flowmodel_t *m, float *latent,
                                   const float *condition, float timestep);

/* Set GPU context for acceleration */
void wubumm_flowmodel_set_gpu(void *gpu);
/* Limit GPU forward to N block layers (0 = all). Useful for staged cosine-sim debugging. */
void wubumm_flowmodel_gpu_set_nlayers(int n);

/* GPU flow-model: upload per-block weights once into VRAM (call after load). */
int wubumm_flowmodel_gpu_upload_weights(wubumm_flowmodel_t *m);

/* Load the full flow transformer from F32 .bin weights on disk (BF16 block weights). */
wubumm_flowmodel_t *wubumm_flowmodel_load(const char *weight_dir, int max_len);

/* Export the partial rotary helper so the GPU path can match the CPU exactly. */
void wubumm_apply_partial_rotary(float *qk, int len, int heads, int head_dim,
                                 int rotary_dim, float theta);

void wubumm_flowmodel_close(wubumm_flowmodel_t *m);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_FLOWMODEL_H */
