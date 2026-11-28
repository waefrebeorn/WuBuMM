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

#endif /* WUBUMM_H3_AUDIO_ENC_H */
