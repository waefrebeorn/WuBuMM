#ifndef WUBUMM_H3_AUDIO_DEC_H
#define WUBUMM_H3_AUDIO_DEC_H

#include <stddef.h>

/* H3 audio VAE decoder config (BigVGAN-style).
 * latent[32] -> dec_in_proj -> 2048 -> conv_pre -> 1024 -> 7x[upsample -> AMP blocks] -> SnakeBeta postact -> conv_post -> 1
 */
#define H3_AUDIO_LATENT_C   32
#define H3_AUDIO_HIDDEN     2048
#define H3_AUDIO_CONV_PRE_C 1024
#define H3_AUDIO_POST_C     8
#define H3_AUDIO_OUT_C      1
#define H3_AUDIO_NUM_STAGES 7

typedef struct {
    const float *c1_w[3], *c1_b[3], *c1_wg[3];
    const float *c2_w[3], *c2_b[3], *c2_wg[3];
    const float *act_alpha[6], *act_beta[6];
    const float *up_filt[6], *down_filt[6];
    int channels;
    int kernels[3];
    int dilations[3];
} h3_amp_block_t;

typedef struct {
    int dim, dilation;
    const float *snake1_a, *snake2_a;
    const float *conv1_w, *conv1_b, *conv1_wg;
    const float *conv2_w, *conv2_b, *conv2_wg;
} h3_resunit_t;

typedef struct {
    /* dec_in_proj: 32 -> 2048 */
    const float *dec_in_w, *dec_in_b;
    /* conv_pre: 2048 -> 1024, k=7 */
    const float *conv_pre_w, *conv_pre_b, *conv_pre_wg;
    /* 7 upsample stages */
    struct {
        /* up_wg exists in the decoder's layout; omitting it here shifted every following
         * field by 8 bytes and made the decoder read garbage for rate/kernel/channels. */
        const float *up_w, *up_b, *up_wg;
        int rate, kernel;
        h3_amp_block_t blocks[3];
        int channels;
    } stages[H3_AUDIO_NUM_STAGES];
    /* activation_post */
    const float *post_alpha, *post_beta;
    const float *post_up_filt, *post_down_filt;
    /* conv_post: 8 -> 1, k=7 */
    const float *conv_post_w, *conv_post_wg;
} h3_audio_decoder_t;

/* Forward declaration */
int h3_audio_decode(h3_audio_decoder_t *dec, const float *latent, float *audio,
                    int num_latent_frames);

/* Single AMP block, for parity diffing against the reference. */
void h3_amp_block_forward_public(h3_amp_block_t *blk, const float *x, float *y, int T);

#endif /* WUBUMM_H3_AUDIO_DEC_H */