/* wubumm_h3.h — Public API for WuBuMM H3 engine (shared library interface).
 *
 * This is the clean C API exposed to Python via ctypes.
 */
#ifndef WUBUMM_H3_H
#define WUBUMM_H3_H

#include <stdint.h>

#ifdef _WIN32
  #define WUBUMM_API __declspec(dllexport)
#else
  #define WUBUMM_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Initialize the H3 engine.
 * weights_dir: path to directory containing INT8 weight files
 * Returns 0 on success, non-zero on failure.
 */
WUBUMM_API int h3_init(const char *weights_dir);

/**
 * Run the denoising loop.
 * latents: [tokens * hidden] float32 array (input: noise, output: denoised)
 * tokens: number of tokens (latent_h * latent_w * latent_t)
 * hidden: hidden dimension (5376 for H3)
 * num_steps: number of denoising steps (4 for turbo)
 * sigma_max: initial noise level (14.6 for H3)
 * sigma_min: final noise level (0.01 for H3)
 * Returns 0 on success.
 */
WUBUMM_API int h3_denoise(float *latents, int tokens, int hidden,
                          int num_steps, float sigma_max, float sigma_min,
                          int *out_dim);

/* Run just the transformer (all 50 blocks) without denoising loop.
 * x: [tokens, hidden] input/output (modified in-place)
 * temb: [8] time embedding
 * Returns 0 on success. */
WUBUMM_API int h3_transformer_only(float *x, int tokens, float *temb);

/* Run a single block (for verification) */
WUBUMM_API int h3_run_block(float *x, int tokens, float *temb, int block_idx);  /* returns output dim (96 for VAE input) */

/**
 * Cleanup the H3 engine.
 */
WUBUMM_API void h3_cleanup(void);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_H3_H */
