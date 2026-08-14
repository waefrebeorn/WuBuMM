/*
 * wubumm_h3_audio_dec.c - WuBuMM engine: H3 audio VAE decoder (BigVGAN).
 * C11. dec_in_proj -> conv_pre -> 7x[upsample -> AMP blocks] -> activation_post -> conv_post.
 *
 * Architecture (from MiniMax-H3 diffusers reference):
 *   latent[32] -> dec_in_proj -> 2048
 *   -> conv_pre(2048->1024, k=7)
 *   -> 7 upsample stages: rates=(5,5,2,2,2,2,2), kernels=(9,9,4,4,4,4,4)
 *     each stage: transposed_conv -> 3x AMP blocks (kernels 3,7,11; dilations 1,3,5)
 *   -> activation_post (SnakeBeta with anti-aliased up/down)
 *   -> conv_post(8->1, k=7) -> clamp[-1,1]
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include "wubumm_h3_conv.h"
#include "wubumm_h3_snake.h"

/* ---- Weight loading helper ---- */
static const float *load_w(const char *dir, const char *name, int count) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); return NULL; }
    float *buf = (float *)malloc(count * sizeof(float));
    fread(buf, sizeof(float), count, f);
    fclose(f);
    return buf;
}

/* ---- AMP Block: parallel dilated conv pairs with alias-free SnakeBeta ---- */
typedef struct {
    /* convs1: [num_kernels] dilated convs */
    const float *c1_w[3], *c1_b[3], *c1_wg[3]; /* weight_v, bias, weight_g */
    /* convs2: [num_kernels] 1x dilation convs */
    const float *c2_w[3], *c2_b[3], *c2_wg[3];
    /* activations: 2 per kernel (before c1, before c2) */
    const float *act_alpha[6], *act_beta[6];
    /* resampling filters */
    const float *up_filt[6], *down_filt[6];
    int channels;
    int kernels[3];
    int dilations[3];
} h3_amp_block_t;

/* ---- Residual Unit (DAC encoder) ---- */
typedef struct {
    const float *snake1_a;
    const float *conv1_w, *conv1_b, *conv1_wg;
    const float *snake2_a;
    const float *conv2_w, *conv2_b, *conv2_wg;
    int dim, dilation;
} h3_resunit_t;

/* ---- Full H3 Audio Decoder ---- */
typedef struct {
    /* dec_in_proj: 32 -> 2048 */
    const float *dec_in_w, *dec_in_b;
    /* conv_pre: 2048 -> 1024, k=7 */
    const float *conv_pre_w, *conv_pre_b, *conv_pre_wg;
    /* 7 upsample stages */
    struct {
        const float *up_w, *up_b, *up_wg; /* transposed conv */
        int rate, kernel;
        h3_amp_block_t blocks[3]; /* 3 AMP blocks per stage */
        int channels; /* channel count at this stage */
    } stages[7];
    /* activation_post */
    const float *post_alpha, *post_beta;
    const float *post_up_filt, *post_down_filt;
    /* conv_post: 8 -> 1, k=7 */
    const float *conv_post_w, *conv_post_wg;
} h3_audio_decoder_t;

/* ---- Forward declarations ---- */
static void h3_amp_block_forward(h3_amp_block_t *blk, const float *x, float *y,
                                  float *tmp1, float *tmp2, int T);
static void h3_resunit_forward(h3_resunit_t *ru, const float *x, float *y, int T);

/* ---- AMP Block forward ---- */
static void h3_amp_block_forward(h3_amp_block_t *blk, const float *x, float *y,
                                  float *tmp1, float *tmp2, int T) {
    int C = blk->channels;
    int num_kernels = 3;

    /* Sum of all kernel paths */
    memset(y, 0, (size_t)C * T * sizeof(float));

    for (int k = 0; k < num_kernels; k++) {
        int ksize = blk->kernels[k];
        int dil = blk->dilations[k];
        int pad = (ksize * dil - dil) / 2;

        /* SnakeBeta activation with anti-aliased resampling */
        int act_idx = k * 2;
        h3_alias_free_activation(x, tmp1, C, T,
                                  blk->act_alpha[act_idx], blk->act_beta[act_idx],
                                  2, 12);
        int T_up = T * 2;

        /* Dilated conv1 */
        h3_conv1d_weight_norm_forward(tmp1, blk->c1_w[k], blk->c1_wg[k],
                                       blk->c1_b[k], tmp2, C, C, ksize, 1,
                                       pad, 1, T_up);

        /* SnakeBeta activation 2 */
        int act_idx2 = k * 2 + 1;
        h3_alias_free_activation(tmp2, tmp1, C, T_up,
                                  blk->act_alpha[act_idx2], blk->act_beta[act_idx2],
                                  2, 12);

        /* Conv2 (dilation=1) */
        int pad2 = (ksize - 1) / 2;
        h3_conv1d_weight_norm_forward(tmp1, blk->c2_w[k], blk->c2_wg[k],
                                       blk->c2_b[k], tmp2, C, C, ksize, 1,
                                       pad2, 1, T_up);

        /* Downsample back and add to output */
        h3_downsample(tmp2, tmp1, C, T_up, 2, 12);
        for (int i = 0; i < C * T; i++) y[i] += tmp1[i];
    }

    /* Average the kernel paths */
    for (int i = 0; i < C * T; i++) y[i] /= num_kernels;

    /* Residual add */
    for (int i = 0; i < C * T; i++) y[i] += x[i];
}

/* ---- Full decoder forward ---- */
int h3_audio_decode(h3_audio_decoder_t *dec, const float *latent, float *audio,
                    int num_latent_frames) {
    if (!dec || !latent || !audio || num_latent_frames <= 0) return 0;

    int T = num_latent_frames;
    float *x = (float *)malloc((size_t)2048 * T * 128 * sizeof(float)); /* workspace */
    float *tmp1 = (float *)malloc((size_t)2048 * T * 128 * sizeof(float));
    float *tmp2 = (float *)malloc((size_t)2048 * T * 128 * sizeof(float));
    if (!x || !tmp1 || !tmp2) { free(x); free(tmp1); free(tmp2); return 0; }

    /* dec_in_proj: 32 -> 2048 */
    h3_conv1d_forward(latent, dec->dec_in_w, dec->dec_in_b, x, 32, 2048, 1, 1, 0, 1, T);

    /* conv_pre: 2048 -> 1024, k=7 */
    int T_pre = T;
    float *buf = tmp1;
    h3_conv1d_weight_norm_forward(x, dec->conv_pre_w, dec->conv_pre_wg,
                                   dec->conv_pre_b, buf, 2048, 1024, 7, 1, 3, 1, T_pre);

    /* 7 upsample stages */
    float *cur = buf;
    float *next = tmp2;

    for (int s = 0; s < 7; s++) {
        int C = dec->stages[s].channels;
        int rate = dec->stages[s].rate;
        int ksize = dec->stages[s].kernel;
        int T_in = T_pre;
        int T_out = T_in * rate;

        /* Upsample: transposed conv */
        h3_conv_transpose1d_forward(cur, dec->stages[s].up_w, dec->stages[s].up_b,
                                     next, (s == 0) ? 1024 : dec->stages[s-1].channels,
                                     C, ksize, rate, (ksize - rate) / 2, T_in);

        /* 3 AMP blocks */
        for (int b = 0; b < 3; b++) {
            h3_amp_block_forward(&dec->stages[s].blocks[b], next, cur, x, tmp1, T_out);
            float *swap = cur; cur = next; next = swap;
        }

        T_pre = T_out;
    }

    /* activation_post: SnakeBeta with anti-aliased resampling */
    h3_alias_free_activation(cur, next, 8, T_pre, dec->post_alpha, dec->post_beta, 2, 12);

    /* conv_post: 8 -> 1, k=7 */
    int T_out = T_pre;
    h3_conv1d_weight_norm_forward(next, dec->conv_post_w, dec->conv_post_wg,
                                   NULL, audio, 8, 1, 7, 1, 3, 1, T_out);

    /* Clamp to [-1, 1] */
    for (int i = 0; i < T_out; i++) {
        if (audio[i] < -1.0f) audio[i] = -1.0f;
        else if (audio[i] > 1.0f) audio[i] = 1.0f;
    }

    free(x); free(tmp1); free(tmp2);
    return T_out;
}
