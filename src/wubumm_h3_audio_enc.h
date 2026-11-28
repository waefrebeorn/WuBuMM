/*
 * wubumm_h3_audio_enc.h - WuBuMM engine: H3 audio VAE encoder (DAC trunk).
 *
 * The decoder is 1:1 with the reference; this is the other half. Layout, from the shipped
 * diffusers reference (models/minimax_h3/components/audio_autoencoder.py):
 *
 *   1 -> 64            conv k=7 pad=3
 *   5 x EncoderBlock   dim 128/256/512/1024/2048, strides 2/4/4/5/5 (product = hop 800)
 *       each block at dim/2: 3 residual units (dilations 1/3/9), Snake, then
 *       conv k=2*stride stride=stride pad=ceil(stride/2) into dim
 *   Snake1d(2048), conv 2048 -> 2048 k=3 pad=1
 *
 * After the trunk the reference runs `pre_block` (LayerNorm -> causal attention with heads
 * MEAN-pooled then adaptively pooled 256->32 -> LayerNorm/GeGLU MLP) and then `mean_proj`
 * /`logs_proj`, which are Conv1d(32,32,1) - NOT Linear. MiniMax-H3 consumes only the
 * posterior mode, which equals the mean, so encoding is deterministic.
 *
 * Opaque structs, no globals; every buffer is caller-provided or malloc'd here and freed on
 * the same path.
 */
#ifndef WUBUMM_H3_AUDIO_ENC_H
#define WUBUMM_H3_AUDIO_ENC_H

#include <stdint.h>

/* One DAC residual unit: Snake -> conv(k=7, dilation) -> Snake -> conv(k=1), + centre-cropped
 * shortcut. All convolutions are weight-normed in the checkpoint, so v/g pairs plus bias. */
typedef struct {
    const float *a1;                 /* Snake alpha         [ch] */
    const float *v1, *g1, *b1;       /* conv k=7, dilation      */
    const float *a2;                 /* Snake alpha         [ch] */
    const float *v2, *g2, *b2;       /* conv k=1                */
} h3_enc_resunit_t;

/* One downsampling block: 3 residual units at dilations 1/3/9, Snake, strided conv. */
typedef struct {
    int dim_in;                      /* channels entering (== dim_out/2) */
    int dim_out;                     /* channels leaving  (doubled)       */
    int stride;
    h3_enc_resunit_t ru[3];
    const float *a_out;              /* Snake before the strided conv */
    const float *v, *g, *b;          /* strided conv dim_in -> dim_out */
} h3_enc_block_t;

typedef struct {
    const float *conv0_v, *conv0_g, *conv0_b;   /* 1 -> 64, k=7, pad=3 */
    h3_enc_block_t blk[5];
    const float *a_final;                       /* Snake1d(2048) */
    const float *v_final, *g_final, *b_final;   /* 2048 -> 2048, k=3, pad=1 */
} h3_audio_encoder_t;

/* pre_block: LayerNorm -> causal attention (heads are MEAN-pooled, then the remaining head
 * dim is adaptively average-pooled 256 -> 32) -> LayerNorm/GeGLU MLP. It rewires the trunk's
 * 2048 channels down to the 32 latent channels the sampler ever sees. */
typedef struct {
    const float *n1_w, *n1_b;          /* LayerNorm(2048) on the attention branch */
    const float *qkv_w;                /* [6144, 2048], bias-less */
    const float *q_bias, *v_bias;      /* [2048] each; the key bias is a frozen zero buffer */
    const float *attn_proj_w, *attn_proj_b;  /* Linear(32, 32) after pooling */
    const float *proj_w, *proj_b;      /* Linear(2048 -> 32) on the shortcut */
    const float *n3_w, *n3_b;          /* LayerNorm(2048) for the shortcut */
    const float *n2_w, *n2_b;          /* LayerNorm(32) on the residual, before the MLP */
    const float *nm_w, *nm_b;          /* LayerNorm(32) INSIDE the MLP - two in series */
    const float *w0_w, *w0_b;          /* [64, 32]  GeGLU gate    */
    const float *w1_w, *w1_b;          /* [64, 32]  GeGLU value   */
    const float *w2_w, *w2_b;          /* [32, 64]  projection    */
    const float *mean_w, *mean_b;      /* Conv1d(32, 32, 1) - NOT a Linear */
    const float *logs_w, *logs_b;
} h3_enc_pre_t;

#define H3_ENC_HEADS 8
#define H3_ENC_HEAD_DIM 256
#define H3_ENC_LATENT_CH 32
#ifndef H3_LN_EPS
#define H3_LN_EPS 1e-5f                  /* PyTorch nn.LayerNorm default */
#endif

/* Standard LayerNorm over the last axis of a [d] vector, in place. Mirrors the
 * implementation already used by the flow model. */
void h3_ln_forward(float *x, const float *w, const float *b, int d, float eps);

/* GELU, approximate="tanh" - the exact form the reference nn.GELU uses. */
float h3_gelu_tanh(float x);

/* x: trunk output, channel-major [2048, T]. y: latents pre-normalisation [32, T].
 * mean/logs: optional [32, T] head outputs (pass NULL to skip). */
void h3_enc_pre_block_forward(const h3_enc_pre_t *pb, const float *x, float *y,
                              float *mean, float *logs, int T);

/* Hop length: prod(strides) = 2*4*4*5*5 */
#define H3_ENC_HOP 800
#define H3_ENC_TRUNK_CH 2048

/* Run one residual unit in place-safe fashion: x [ch*T] -> y [ch*T]; T unchanged.
 * scratch must hold at least 2*ch*T floats. */
void h3_enc_resunit_forward(const h3_enc_resunit_t *ru, const float *x, float *y,
                            float *scratch, int ch, int T, int dilation);

/* Run one encoder block: x [dim_in*T] -> y [dim_out*T_out]. *T_out receives the new length.
 * scratch must hold at least dim_in*(T+2) + dim_out*T floats; call h3_enc_block_scratch()
 * for the exact requirement. */
void h3_enc_block_forward(const h3_enc_block_t *blk, const float *x, float *y,
                          float *scratch, int T, int *T_out);

/* Scratch floats needed by h3_enc_block_forward for a given input length. */
size_t h3_enc_block_scratch(const h3_enc_block_t *blk, int T);

/* Full DAC trunk: mono wave [T] -> [H3_ENC_TRUNK_CH, frames]. frames = ceil(T/HOP).
 * Returns 0 on success, non-zero on allocation failure or bad geometry. `out` is malloc'd
 * by this function and must be freed by the caller. */
int h3_audio_encode_trunk(const h3_audio_encoder_t *enc, const float *wave, int T,
                          float **out, int *out_ch, int *out_frames);

/* End-to-end encode of one or more mono channels, matching MiniMaxH3AudioVAE.encode:
 * right-pad to a multiple of H3_ENC_HOP, run the trunk and pre_block, take the posterior MEAN,
 * then normalise per latent channel with the shipped constants (the decoder multiplies them back
 * by std and adds mean, so this is that inverse).
 *
 * `channels` holds n_ch mono buffers of T samples each; `out` receives [32*n_ch, frames] with row
 * c*n_ch + ch so it matches the reference's flat [32, n_ch, T] layout. Caller frees `out`.
 * Returns 0 on success. */
int h3_audio_encode(const h3_audio_encoder_t *enc, const h3_enc_pre_t *pre,
                    const float *const *channels, int n_ch, int T,
                    const float *lat_mean, const float *lat_std,
                    float **out, int *out_frames);

#endif /* WUBUMM_H3_AUDIO_ENC_H */
