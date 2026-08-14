/*
 * wubumm_gguf.h — WuBuMM engine: GGUF weight loader for H3 model.
 *
 * Reads the MiniMax-H3 GGUF file and extracts weights into the
 * wubumm_h3model_t structure. Supports Q2_K and Q2_K_M quantizations.
 *
 * Self-contained C11. Uses mmap for zero-copy weight access.
 * Reuses the quantized-first approach: weights stay in their native
 * quantized format until the kernel needs them.
 */
#ifndef WUBUMM_GGUF_H
#define WUBUMM_GGUF_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* GGUF value types */
#define GGUF_TYPE_UINT8   0
#define GGUF_TYPE_INT8    1
#define GGUF_TYPE_UINT16  2
#define GGUF_TYPE_INT16   3
#define GGUF_TYPE_UINT32  4
#define GGUF_TYPE_INT32   5
#define GGUF_TYPE_FLOAT32 6
#define GGUF_TYPE_BOOL    7
#define GGUF_TYPE_STRING  8
#define GGUF_TYPE_ARRAY   9
#define GGUF_TYPE_UINT16_ 10
#define GGUF_TYPE_INT64   11
#define GGUF_TYPE_FLOAT64 12

/* Tensor types (quantization formats) */
#define GGML_TYPE_F32    0
#define GGML_TYPE_F16    1
#define GGML_TYPE_Q4_0   2
#define GGML_TYPE_Q4_1   3
#define GGML_TYPE_Q5_0   6
#define GGML_TYPE_Q5_1   7
#define GGML_TYPE_Q8_0   8
#define GGML_TYPE_Q8_1   9
#define GGML_TYPE_Q2_K   10
#define GGML_TYPE_Q3_K   11
#define GGML_TYPE_Q4_K   12
#define GGML_TYPE_Q5_K   13
#define GGML_TYPE_Q6_K   14
#define GGML_TYPE_Q8_K   15
#define GGML_TYPE_IQ2_XXS 16
#define GGML_TYPE_IQ2_XS  17
#define GGML_TYPE_IQ3_XXS 19
#define GGML_TYPE_IQ1_S   20
#define GGML_TYPE_IQ4_NL  22
#define GGML_TYPE_IQ3_S   23
#define GGML_TYPE_IQ2_S   25
#define GGML_TYPE_IQ4_XS  27
#define GGML_TYPE_I8      28
#define GGML_TYPE_I16     29
#define GGML_TYPE_I32     30

typedef struct {
    char *name;
    uint32_t type;       /* GGML_TYPE_* */
    uint64_t offset;     /* file offset to data */
    int n_dims;
    uint64_t dims[4];
    uint64_t n_elements;
} gguf_tensor_t;

typedef struct {
    void *data;          /* mmap'd file */
    size_t size;         /* file size */
    int fd;              /* file descriptor */
    /* header */
    uint32_t magic;
    uint32_t version;
    uint64_t n_tensors;
    uint64_t n_kv;
    /* key-value */
    char **keys;
    uint8_t *value_types;
    void **values;
    /* tensors */
    gguf_tensor_t *tensors;
    /* tensor data start */
    uint64_t data_offset;
} gguf_ctx_t;

/* Open a GGUF file. Returns NULL on error. */
gguf_ctx_t *gguf_open(const char *path);

/* Close and unmap. */
void gguf_close(gguf_ctx_t *ctx);

/* Find a tensor by name. Returns NULL if not found. */
const gguf_tensor_t *gguf_find_tensor(const gguf_ctx_t *ctx, const char *name);

/* Get tensor data as raw bytes (for quantized types). */
const void *gguf_tensor_data(const gguf_ctx_t *ctx, const gguf_tensor_t *t);

/* Dequantize a single tensor to F32. Caller frees. Returns NULL on error. */
float *gguf_tensor_to_f32(const gguf_ctx_t *ctx, const gguf_tensor_t *t);

/* Get tensor data as F32 (dequantizes if needed). Caller frees. */
float *gguf_get_f32(const gguf_ctx_t *ctx, const char *name);

/* Get tensor data as-is (quantized). */
const void *gguf_get_raw(const gguf_ctx_t *ctx, const char *name);

/* Get tensor info. */
const gguf_tensor_t *gguf_get_tensor(const gguf_ctx_t *ctx, const char *name);

/* Print all tensor names (for debugging). */
void gguf_list_tensors(const gguf_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_GGUF_H */
