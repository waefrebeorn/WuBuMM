/* h3vk2_wload.h — weight-store access: dtype checks, typed loads, i8 overlay pick, row dequant.
 *
 * Split out of h3vk2_safetensors_v2.c (3,832-line monolith) on 2026-11-29.
 * The store handles and the convrot flag are the ONLY state this module needs, so they live inside
 * an opaque struct: callers cannot reach in and corrupt them, and the header pulls in nothing but the
 * safetensors store interface.
 */
#ifndef H3VK2_WLOAD_H
#define H3VK2_WLOAD_H

#include <stdint.h>
#include "wubumm_safetensors.h"

/* Opaque. Holds: the INT8 overlay store (or NULL) and whether ConvRot un-rotation is required. */
typedef struct h3vk2_wload h3vk2_wload;

h3vk2_wload *h3vk2_wload_create(wubumm_st_t *i8_store, int convrot);
void         h3vk2_wload_destroy(h3vk2_wload *w);

/* 1 when the tensor exists in this store as I8. */
int h3vk2_wload_is_i8(wubumm_st_t *st, const char *name);

/* Loads exactly rows*cols floats into dst; -1 on a shape mismatch. */
int h3vk2_wload_float_matrix(wubumm_st_t *st, const char *name, float *dst, int64_t rows, int64_t cols);

/* Copies `count` raw I8 bytes out of the store. */
int h3vk2_wload_i8(wubumm_st_t *st, const char *name, uint8_t *dst, int64_t count);

/* Loads a tensor as F32; returns an owned buffer, or NULL when it is missing/short. */
float *h3vk2_wload_f32(wubumm_st_t *st, const char *name, int64_t expected_count);

/* Load an F32 tensor straight into the caller's buffer (no intermediate copy). */
int h3vk2_wload_f32_direct(wubumm_st_t *st, const char *name, float *dst, int64_t count);

/* Load a BF16 tensor, converted to F32, into the caller's buffer. */
int h3vk2_wload_bf16_f32(wubumm_st_t *st, const char *name, float *dst, int64_t count);

/* Prefer the INT8 overlay for this tensor when it carries it as I8; otherwise return `base`. */
wubumm_st_t *h3vk2_wload_pick(h3vk2_wload *w, wubumm_st_t *base, const char *name);

/* dst = src * scale[row], then Hadamard un-rotation when the checkpoint needs ConvRot. */
void h3vk2_wload_dequant_rows(h3vk2_wload *w, float *dst, const int8_t *src, const float *scale,
                              int rows, int cols);

#endif /* H3VK2_WLOAD_H */
