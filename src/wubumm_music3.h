/*
 * wubumm_music3.h — WuBuMM engine: full Music3 E2E generation pipeline.
 *
 * Ties together the complete Music3 generation chain:
 *   1. Qwen3 8B LLM: text+lyrics → semantic conditioning
 *   2. Flow-matching transformer: 36-block denoising in latent space
 *   3. Euler sampler with TeaCache adaptive step skipping
 *   4. Output: denoised latent [128, frames] ready for VAE decode
 *
 * This is the entry point for "generate a song" — it orchestrates
 * all the kernel modules into a working pipeline.
 *
 * Pure C11, self-contained.
 */
#ifndef WUBUMM_MUSIC3_H
#define WUBUMM_MUSIC3_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_music3 wubumm_music3_t;

/* Music3 geometry constants */
#define MUSIC3_LATENT_DIM    128
#define MUSIC3_COND_DIM      2048
#define MUSIC3_HIDDEN        2048
#define MUSIC3_HEADS         32
#define MUSIC3_HEAD_DIM      64
#define MUSIC3_FFN_INNER     8192
#define MUSIC3_ROTARY_DIM    32
#define MUSIC3_LAYERS        36
#define MUSIC3_MAX_LEN       1024

/* Create the Music3 pipeline.
 * llm_weights: Qwen3 8B weights (see wubumm_model)
 * flow_weights: flow-matching transformer weights (see wubumm_flowmodel)
 * max_len: maximum sequence length (frames) */
wubumm_music3_t *wubumm_music3_create(
    void *llm_model,      /* wubumm_model_t* */
    void *flow_model,     /* wubumm_flowmodel_t* */
    int max_len);

/* Generate audio from text prompt + lyrics.
 * prompt: text description of the music
 * lyrics: lyrics text (optional, can be NULL)
 * negative_prompt: negative text (optional)
 * num_steps: denoising steps (20-50, more = better quality)
 * cfg_scale: classifier-free guidance scale (1.0 = no guidance)
 * seed: random seed
 * output: [128, num_frames] latent buffer (caller allocates)
 * num_frames: output frames (depends on song length)
 * Returns: 0 on success, -1 on error */
int wubumm_music3_generate(wubumm_music3_t *m,
                           const char *prompt,
                           const char *lyrics,
                           const char *negative_prompt,
                           int num_steps,
                           float cfg_scale,
                           uint64_t seed,
                           float *output,
                           int num_frames);

/* Generate the denoised latent, using a caller-supplied condition tensor
 * (cond_dim * max_len, channel-major) instead of the internal zero condition.
 * cond may be NULL for unconditional. Same semantics as wubumm_music3_generate
 * for the output latent. Returns 0 on success, -1 on error. */
int wubumm_music3_generate_cond(wubumm_music3_t *m,
                                const char *prompt,
                                const char *lyrics,
                                const char *negative_prompt,
                                int num_steps, float cfg_scale, uint64_t seed,
                                float *output, const float *cond, int num_frames);

/* Set the vocoder (128-dim latent -> audio). Call before
 * wubumm_music3_generate_audio. Pipeline references it (caller-owned). */
void wubumm_music3_set_vocoder(wubumm_music3_t *m, void *vocoder);

/* Full E2E: denoise 128-dim latent then decode to stereo audio via the vocoder.
 * audio_out: caller-alloc'd, >= 2 * num_frames * wubumm_vocoder_total_stride() floats
 * audio_len: filled with produced interleaved stereo sample count (0 on error)
 * Returns: 0 ok, -1 bad args, -2 no vocoder wired */
int wubumm_music3_generate_audio(wubumm_music3_t *m,
                                 const char *prompt, const char *lyrics,
                                 const char *negative_prompt,
                                 int num_steps, float cfg_scale, uint64_t seed,
                                 float *audio_out, int *audio_len, int num_frames);

/* Get the number of denoising steps actually used (after TeaCache skipping) */
int wubumm_music3_actual_steps(const wubumm_music3_t *m);

/* Get performance stats */
double wubumm_music3_step_time_ms(const wubumm_music3_t *m);

void wubumm_music3_destroy(wubumm_music3_t *m);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_MUSIC3_H */
