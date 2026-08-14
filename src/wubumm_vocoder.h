/*
 * wubumm_vocoder.h — WuBuMM engine: RVQ depth decoder (vocoder) for Music3.
 *
 * The MiniMaxMusic3RVQDepthDecoder converts denoised latents into actual
 * audio waveforms. It uses:
 *   - 8 codebooks (RVQ layers), each with vocab size 1024
 *   - 4 transformer layers (hidden=4096, heads=16, intermediate=6144)
 *   - Cross-attention between codebook predictions
 *   - Final projection to audio samples
 *
 * This is the LAST stage: latent [128, frames] → audio [samples].
 *
 * Pure C11, self-contained.
 */
#ifndef WUBUMM_VOCODER_H
#define WUBUMM_VOCODER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VOCODER_VOCAB_SIZE   1024
#define VOCODER_NUM_CODEBOOKS 8
#define VOCODER_HIDDEN       4096
#define VOCODER_HEADS        16
#define VOCODER_HEAD_DIM     256
#define VOCODER_FFN          6144
#define VOCODER_LAYERS       4
#define VOCODER_MAX_POS      16

typedef struct wubumm_vocoder wubumm_vocoder_t;

/* Create vocoder.
 * weights: pointer to packed weight array (see weight layout doc)
 * max_seq: maximum sequence length */
wubumm_vocoder_t *wubumm_vocoder_create(const float *weights, int max_seq);

/* Decode latent to audio.
 * latent: [128, frames] denoised latent from flow matching
 * audio: output audio samples [frames * hop_length]
 * frames: number of frames in the latent
 * Returns: number of audio samples written */
int wubumm_vocoder_decode(wubumm_vocoder_t *v, const float *latent,
                          float *audio, int frames);

void wubumm_vocoder_destroy(wubumm_vocoder_t *v);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_VOCODER_H */
