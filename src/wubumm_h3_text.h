/* wubumm_h3_text.h — spec text conditioning for MiniMax-H3.
 *
 * The H3 DiT does NOT consume the raw Qwen3-VL hidden states. The reference
 * runtime (ComfyUI-RH-MiniMax-H3 runtime/dit/_impl.py::refine_prompt_embeds)
 * does:
 *
 *   text = condition_proj(qwen_hidden)                    # 5120 -> 5376
 *   for blk in token_refiner.blocks[0:2]:                 # 2 full transformer blocks
 *       text += attn(norm1(text))                         # full self-attention, NO rope
 *       text += mlp(norm2(text))                          # SwiGLU (gate first half)
 *   text = final_norm(text)                               # RMSNorm, eps 1e-5
 *
 * Skipping this feeds unrefined conditioning into the 50 denoising blocks and
 * produces a latent that decodes to per-token mosaic tiles.
 */
#ifndef WUBUMM_H3_TEXT_H
#define WUBUMM_H3_TEXT_H

#include <stdint.h>

#include "wubumm_safetensors.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Returns malloc'd [tokens, hidden] f32 (caller frees) or NULL on failure.
 * raw: [tokens, text_dim] f32, Qwen3-VL layer-50 hidden states (unnormalized). */
float *wubumm_h3_text_refine(wubumm_st_t *st,
                             const float *raw, int tokens, int text_dim,
                             int hidden, int heads, int head_dim, int ffn,
                             float eps);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_H3_TEXT_H */
