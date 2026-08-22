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
