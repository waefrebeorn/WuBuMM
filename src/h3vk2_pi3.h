/* h3vk2_pi3.h — pi-H3 LoRA adapter: key-dialect mapping + LoRA application.
 *
 * Split out of h3vk2_safetensors_v2.c (4,015-line monolith) on 2026-11-29.
 * Only include: wubumm_safetensors.h (the adapter store this module resolves names against).
 * No GPU types, no pipeline state.
 *
 * pi-H3 adapters come in two key dialects:
 *   DWD / int8_convrot : blocks.N.attn.out_proj, blocks.N.mlp.fc1|fc2, final_layer.*
 *   plain (diffusers)  : transformer_blocks.N.attn.to_out.0, ff.net.0.proj, ff.net.2,
 *                        norm_out.*, proj_out.*, audio_proj_out.*
 * pi3_key() maps a canonical (DWD) name onto whichever dialect the adapter actually carries.
 */
#ifndef H3VK2_PI3_H
#define H3VK2_PI3_H

#include <stddef.h>
#include "wubumm_safetensors.h"

/* The loaded adapter, or NULL. Exposed as a variable because the weight loader branches on it
 * directly (pi3_has(name) ? pi3_adapter : base_store) in a dozen places. */
extern wubumm_st_t *pi3_adapter;

/* Install the adapter and its LoRA scale. Pass NULL to unload. */
void pi3_set_adapter(wubumm_st_t *adapter, float scale);

/* The installed LoRA scale (1.0 default). */
float pi3_get_scale(void);

/* Number of tensors in the adapter (0 when none). */
int pi3_adapter_tensors(void);

/* 1 when the adapter carries this canonical name (following the dialect alias). */
int pi3_has(const char *name);

/* Resolve a canonical name to the key present in the adapter, or NULL. Writes the alias into buf. */
const char *pi3_key(const char *name, char *buf, size_t sz);

/* w += scale * B @ A, where A is [rank, in_dim] and B is [out_dim, rank], if the adapter has them.
 *
 * rank <= 0 derives the rank from the adapter itself (A.count / in_dim) instead of trusting a caller
 * constant: adapters are rank-agnostic on disk, and a hardcoded rank silently no-ops any adapter whose
 * rank differs. Returns 1 when applied, 0 when the adapter simply has no LoRA for this tensor (blocks
 * 46-49 ship full INT8 weights), and -1 on a shape that does not fit -- the caller must fail on -1
 * rather than continue with un-adapted weights. */
int pi3_apply_lora(const char *base_name, float *w, int out_dim, int in_dim, int rank);

#endif /* H3VK2_PI3_H */
