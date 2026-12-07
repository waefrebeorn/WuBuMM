/* h3vk2_blockw.h — one transformer block's weights: the record, its loader, its destructor.
 *
 * Split out of h3vk2_safetensors_v2.c (3,773-line monolith) on 2026-11-29.
 * The loader no longer knows how big the model is: IH/H/FD arrive as h3vk2_bwdims, and the
 * INT8-overlay/convrot state arrives as the opaque h3vk2_wload handle. That seam is what lets the
 * same code serve a second architecture instead of being copy-pasted into h3vk2_safetensors.c.
 */
#ifndef H3VK2_BLOCKW_H
#define H3VK2_BLOCKW_H

#include <stdint.h>
#include "wubumm_safetensors.h"
#include "h3vk2_wload.h"

/* Model geometry for one block. H = hidden, IH = inner hidden (qkv), FD = ffn dim. */
/* ADALN_SZ is ADALN_GROUPS * H and TE is the timestep-embedding width; both are geometry, so they
 * travel with the rest of it instead of living as macros in the caller. */
typedef struct { int IH, H, FD, TE, HDIM, ADALN_SZ; } h3vk2_bwdims;

typedef struct {
    float *qkv, *out, *fc1, *fc2;  /* Dequantized FP32 weights */
    int8_t *qkv_i8, *out_i8, *fc1_i8, *fc2_i8;  /* raw INT8 when GPU dequant */
    const uint16_t *qkv_f16, *out_f16, *fc1_f16, *fc2_f16;  /* raw F16 when GPU widen */
    float *qkv_scale, *out_scale, *fc1_scale, *fc2_scale;
    float *adaln_w, *adaln_b;
    float *norm1, *norm2;  /* RMSNorm weights */
    float *norm_q, *norm_k; /* QK per-head-dim RMSNorm weights */
    int lora_folded;       /* CodecOPSD LoRA already folded into the host arrays (once per load) */
    uint32_t lora_owned_mask; /* families whose *_f16 pointer is a fold-owned malloc (free before replace) */
} BlockWeights;

/* Load block `bi` from `st` (with the INT8 overlay applied when `wl` carries one).
 * Returns 0 on success, -1 on allocation/shape failure. */
int  h3vk2_blockw_load(h3vk2_wload *wl, wubumm_st_t *st, int bi,
                       const h3vk2_bwdims *d, int gpu_dequant, int gpu_widen, BlockWeights *bw);

/* Release every buffer the loader allocated. Safe on a zeroed record. */
void h3vk2_blockw_free(BlockWeights *bw);

#endif /* H3VK2_BLOCKW_H */
