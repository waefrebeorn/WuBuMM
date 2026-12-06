/* h3vk2_dwd_load.h — load a pi-H3 DWD adapter's pixel head into f32 weights.
 *
 * Reads `pi_h3_{2,4}step_dwd_adapter_int8_convrot.safetensors` and fills:
 *   - h3vk2_sol_head_w        (the Sol-H3 decoder tail: expansion, 8 blocks, norm, pixel projections)
 *   - h3vk2_dwd_norm_out_w    (the outer modulated norm: linear 8 -> 2*5376)
 *
 * Quantisation, verified from the file's own `comfy_quant` blobs (all 44 I8 tensors agree):
 *   {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}
 * so every I8 matrix is dequantised as w[i] * scale[row] and then ConvRot-un-rotated. That is
 * exactly what h3vk2_wload_dequant_rows() does when the wload handle is created with convrot = 1.
 *
 * f32 residency is ~2.4 GB for the 2-step adapter (44 I8 matrices dominate). Weights are borrowed
 * pointers into one arena owned by the handle, so freeing the handle frees everything.
 */
#ifndef H3VK2_DWD_LOAD_H
#define H3VK2_DWD_LOAD_H

#include <stddef.h>
#include "h3vk2_dwd_norm_out.h"
#include "h3vk2_sol_head.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct h3vk2_dwd_weights h3vk2_dwd_weights;

/* The 2-step / 4-step adapters share one architecture; the only difference is the step count in the
 * weights' training, not the shapes. Returns NULL and writes `err` (when given) on any mismatch. */
h3vk2_dwd_weights *h3vk2_dwd_weights_load(const char *adapter_path,
                                          const h3vk2_sol_head_cfg *cfg,
                                          float norm_out_eps,
                                          char *err, size_t errlen);

void h3vk2_dwd_weights_free(h3vk2_dwd_weights *w);

const h3vk2_sol_head_w       *h3vk2_dwd_head_w(const h3vk2_dwd_weights *w);
const h3vk2_dwd_norm_out_w   *h3vk2_dwd_normout_w(const h3vk2_dwd_weights *w);
const h3vk2_sol_head_cfg     *h3vk2_dwd_cfg(const h3vk2_dwd_weights *w);

/* Bytes of f32 arena held (diagnostics / VRAM planning). */
size_t h3vk2_dwd_weights_bytes(const h3vk2_dwd_weights *w);

#ifdef __cplusplus
}
#endif
#endif /* H3VK2_DWD_LOAD_H */
