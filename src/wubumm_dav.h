/*
 * wubumm_dav.h — WuBuMM engine: DAV (Discrete Audio VAE) tokenizer.
 *
 * The dav.pth file contains the COMPLETE audio tokenizer:
 *   - encoder: conv1d audio → latent (with Snake activations, gated conv)
 *   - flow: normalize latent distribution (conv-attention flow steps)
 *   - decoder: latent → audio (mirror of encoder)
 *   - mean_proj, logs_proj: VAE reparameterization
 *   - dec_in_proj: decoder input projection
 *
 * This is the piece MiniMax didn't document separately — it's bundled
 * in dav.pth. We reverse-engineered it from the weight structure.
 *
 * Encoder architecture (stride = 4×8×16×16 = 8192):
 *   block.0: Conv1d(1→64, k=7) gated
 *   block.1: 4× res_unit(Snake→Conv7→Snake→Conv1) + upsample(64→128, s=4)
 *   block.2: 4× res_unit + upsample(128→256, s=8)
 *   block.3: 4× res_unit + upsample(256→512, s=16)
 *   block.4: 4× res_unit + upsample(512→1024, s=16)
 *   block.5: Snake(1024)
 *   block.6: Conv1d(1024→1024, k=3) gated
 *
 * Flow architecture (4 flow steps):
 *   Each: pre(Conv1d ch→256) → 3× conv-attn layers → post(Conv1d 256→ch)
 *
 * Pure C11, self-contained.
 */
#ifndef WUBUMM_DAV_H
#define WUBUMM_DAV_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_dav wubumm_dav_t;

/* Create DAV tokenizer from weight array.
 * weights: pointer to packed weight data (from dav.pth via safetensors)
 * max_samples: maximum audio samples per forward pass */
wubumm_dav_t *wubumm_dav_create(const float *weights_dict, int max_samples);

/* Encode audio → latent.
 * audio: [num_samples] mono PCM float32
 * latent: [num_frames × 32] output latent codes
 * num_samples: length of audio
 * Returns: number of frames produced */
int wubumm_dav_encode(wubumm_dav_t *dav, const float *audio,
                       float *latent, int num_samples);

/* Decode latent → audio.
 * latent: [num_frames × 32] latent codes
 * audio: [num_samples] output PCM float32
 * num_frames: number of latent frames
 * Returns: number of samples produced */
int wubumm_dav_decode(wubumm_dav_t *dav, const float *latent,
                       float *audio, int num_frames);

void wubumm_dav_destroy(wubumm_dav_t *dav);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_DAV_H */
