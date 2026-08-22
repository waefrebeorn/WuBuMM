/*
 * wubumm_dav.h — WuBuMM engine: DAV (Discrete Audio VAE) tokenizer.
 *
 * Complete audio tokenizer reverse-engineered from dav.pth.
 * Turns real audio into the latent codes the Music3 model understands.
 *
 * Pipeline: audio → encoder → mean/logs_proj → reparameterize → flow → latent
 * Reverse:  latent → flow_inverse → dec_in_proj → decoder → audio
 *
 * Pure C11, self-contained. Opaque struct, minimal includes.
 */
#ifndef WUBUMM_DAV_H
#define WUBUMM_DAV_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_dav wubumm_dav_t;

/* Create DAV tokenizer from a directory of raw binary weight files.
 * weight_dir: path to directory containing .bin weight files + manifest.json
 * max_samples: maximum audio samples per forward pass
 * Returns: initialized DAV tokenizer, NULL on error */
wubumm_dav_t *wubumm_dav_create(const char *weight_dir, int max_samples);

/* Encode audio → latent.
 * audio: [num_samples] mono PCM float32, range [-1, 1]
 * latent: [num_frames * 64] output POST-flow latent codes (row-major)
 * num_samples: length of audio
 * preflow_latent: if non-NULL, [num_frames * 64] output PRE-flow latent codes.
 *                 Use this for decoding (the decoder expects pre-flow latent).
 * Returns: number of frames produced (0 on error) */
int wubumm_dav_encode(wubumm_dav_t *dav, const float *audio,
                       float *latent, int num_samples, float *preflow_latent);

/* Decode latent → audio.
 * latent: [num_frames * 64] PRE-flow latent codes (use preflow_latent from encode)
 * audio: [num_samples] output PCM float32
 * num_frames: number of latent frames
 * Returns: number of samples produced (0 on error) */
int wubumm_dav_decode(wubumm_dav_t *dav, const float *latent,
                       float *audio, int num_frames);

/* Get the expected number of samples for a given number of frames */
int wubumm_dav_samples_per_frame(void);

/* Get the total stride (samples per frame) */
int wubumm_dav_total_stride(void);

void wubumm_dav_destroy(wubumm_dav_t *dav);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_DAV_H */
