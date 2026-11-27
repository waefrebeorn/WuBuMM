/*
 * wubumm_st.h — WuBuMM safetensors reader (self-contained C11, Windows).
 *
 * Loads .safetensors shards (Music3 Qwen3 LLM, flow-matching transformer,
 * H3 VAEs). Zero-copy via Windows mmap (MapViewOfFile); 64-bit file sizes
 * (the "magic 1-bit" fix — ftell is 32-bit on Windows and overflows >2GB).
 *
 * API: open a shard, find tensors by name, read as F32 (dequantizing F16/BF16
 * on the fly). Self-contained: only Win32 + CRT, no external deps.
 */
#ifndef WUBUMM_ST_H
#define WUBUMM_ST_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

typedef enum {
    WST_F32 = 0, WST_F16 = 1, WST_BF16 = 2, WST_F8 = 3,
    WST_I8 = 4, WST_I16 = 5, WST_I32 = 6, WST_I64 = 7,
    WST_BOOL = 8, WST_NF4 = 9
} wst_dtype_t;

typedef struct wst_tensor {
    char *name;
    wst_dtype_t dtype;
    uint64_t shape[8];
    int n_dims;
    uint64_t offset;      /* byte offset of data within the file */
    uint64_t n_elements;  /* product of shape */
} wst_tensor_t;

typedef struct wst_ctx wst_ctx_t;

/* Open a .safetensors file. Returns NULL on any failure. */
wst_ctx_t *wst_open(const char *path);

/* Number of tensors / tensor by index / find by name. */
int64_t wst_n_tensors(const wst_ctx_t *ctx);
const wst_tensor_t *wst_tensor_by_index(const wst_ctx_t *ctx, int64_t idx);
const wst_tensor_t *wst_find_tensor(const wst_ctx_t *ctx, const char *name);

/* Read a tensor as F32 into out (n_elements floats). Dequantizes F16/BF16/F8.
 * Returns 1 on success, 0 on failure - note the odd polarity: a non-zero return means the
 * read worked. Callers should test `if (!wst_read_tensor_f32(...))`. */
int wst_read_tensor_f32(const wst_ctx_t *ctx, const wst_tensor_t *t, float *out);

/* Direct pointer to the raw tensor bytes (zero-copy, mmap'd). */
const void *wst_tensor_raw(const wst_ctx_t *ctx, const wst_tensor_t *t);

/* Read a tensor with an NF4 scale companion: t is NF4 codes, scale_name is
 * the "<t>.scaling_factor" F32 tensor. Dequantizes into out. */
int wst_read_tensor_nf4(const wst_ctx_t *ctx, const wst_tensor_t *t,
                        const wst_tensor_t *scale, float *out);

void wst_close(wst_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_ST_H */
