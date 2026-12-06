/* h3vk2_dwd_apply.h — the DWD pixel decode bridge: raw denoiser hidden rows in, pixels out.
 *
 * Composition (verified against the reference source, not assumed):
 *   features  = final-layer hidden states of the VIDEO rows      [t*h*w][5376]
 *   normed    = dwd_norm_out(features, t_emb, row)               (h3vk2_dwd_norm_out)
 *   pixels    = sol_head(normed, token grid)                     (h3vk2_sol_head)
 *   pixels in [-1,1] -> (p + 1) * 0.5                            (caller's choice)
 *
 * The head's own per-block modulation is pre-baked in the adapter's scale1/scale2 tensors, so the
 * only runtime conditioning is the 8-dim t_emb that dwd_norm_out projects.
 *
 * Geometry: the token grid is (t, h, w) latent tokens; each token covers 32x32 pixels, i.e. the head
 * expands each token into 2x2 Sol patches of 16x16. Output pixels are [frames][3][h*32][w*32].
 */
#ifndef H3VK2_DWD_APPLY_H
#define H3VK2_DWD_APPLY_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque: owns the loaded adapter weights (2.36 GB f32 for the 2-step file) so a decode can be
 * called repeatedly without reloading. */
typedef struct h3vk2_dwd_decoder h3vk2_dwd_decoder;

/* Load once. `in_ch` is the denoiser hidden size (5376), `t_dim` the t_emb width (8).
 * Returns NULL and fills `err` on failure. */
h3vk2_dwd_decoder *h3vk2_dwd_decoder_open(const char *adapter_path, int in_ch, int t_dim,
                                          float eps, char *err, size_t errlen);

void h3vk2_dwd_decoder_close(h3vk2_dwd_decoder *d);

/* Pixel buffer size in floats for a given token grid: frames * 3 * (h*32) * (w*32). */
size_t h3vk2_dwd_pixels_needed(const h3vk2_dwd_decoder *d, int t, int h, int w, int *out_frames);

/* Decode. `features` is [t*h*w][in_ch] in token order (t-major). `pixels` receives
 * [frames][3][h*32][w*32] in [-1,1]. Returns 0 on success, -1 on bad args/allocation. */
int h3vk2_dwd_decode(h3vk2_dwd_decoder *d,
                     const float *features, const float *t_emb,
                     int t, int h, int w,
                     float *pixels, int *out_frames);

/* Bytes of adapter weights held (diagnostics). */
size_t h3vk2_dwd_decoder_bytes(const h3vk2_dwd_decoder *d);

#ifdef __cplusplus
}
#endif
#endif /* H3VK2_DWD_APPLY_H */
