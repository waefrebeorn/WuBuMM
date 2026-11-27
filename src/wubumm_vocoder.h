/*
 * wubumm_vocoder.h — WuBuMM engine: MiniMax Music 3 Vocoder (DAC-style decoder).
 *
 * Decodes 128-channel flow-matched latents into stereo audio at 44.1kHz.
 * Architecture: DAC-style with weight-normalized convolutions, Snake activation,
 * dilated residual units (1,3,9), and tanh output.
 */
#ifndef WUBUMM_VOCODER_H
#define WUBUMM_VOCODER_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_vocoder wubumm_vocoder_t;

/* Internal definition (for direct-weight loaders) */
struct wubumm_vocoder {
    /* Config */
    int latent_channels;   /* 128 */
    int decoder_input_dim; /* 1024 */
    int decoder_hidden_dim; /* 1536 */
    int upsample_ratios[4]; /* {8, 8, 4, 2} */
    int sampling_rate; /* 44100 */
    
    /* Weights */
    float *dec_in_w, *dec_in_b;
    float *conv_in_w, *conv_in_b;
    float *conv_out_w, *conv_out_b;
    
    /* Per-block weights */
    struct {
        float *snake_a;
        float *up_w, *up_b;
        struct {
            float *snake1_a, *snake2_a;
            float *c1_w, *c1_b;
            float *c2_w, *c2_b;
        } res[3];
    } blocks[4];
    
    float *snake_out_a;
    
    /* Workspace */
    float *ws1, *ws2, *ws3;
    int max_samples;
};

/* Create vocoder from a directory of raw binary weight files */
wubumm_vocoder_t *wubumm_vocoder_create(const char *weight_dir, int max_samples);

/* Decode latent → audio.
 * latent: [128 * num_frames] flow-matched latents (row-major: channel-major, i.e. [ch][t])
 * audio: [num_samples] output mono PCM float32 (range [-1, 1])
 * num_frames: number of latent frames
 * Returns: number of samples produced (0 on error) */
int wubumm_vocoder_decode(wubumm_vocoder_t *v, const float *latent, float *audio, int num_frames);

/* Get total stride (samples per frame) */
int wubumm_vocoder_total_stride(void);

/* Get sampling rate */
int wubumm_vocoder_sampling_rate(void);

void wubumm_vocoder_destroy(wubumm_vocoder_t *v);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_VOCODER_H */
