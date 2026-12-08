/*
 * wubumm_safetensors.h — Minimal safetensors loader for WuBuMM
 * Reads .safetensors files directly (JSON header + raw tensor data).
 * Supports: FP32, FP16, BF16, INT8 tensors. Mmap'd for zero-copy access.
 *
 * Usage:
 *   wubumm_st_t *st = wubumm_st_open("model.safetensors");
 *   float *data = wubumm_st_get_f32(st, "blocks.0.attn.qkv_proj.weight");
 *   uint8_t *i8 = wubumm_st_get_i8(st, "blocks.0.attn.qkv_proj.weight");
 *   wubumm_st_close(st);
 */
#ifndef WUBUMM_SAFETENSORS_H
#define WUBUMM_SAFETENSORS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    ST_DTYPE_ERROR = 0,
    ST_DTYPE_F32,
    ST_DTYPE_F16,
    ST_DTYPE_BF16,
    ST_DTYPE_I8,
    ST_DTYPE_U8,   /* unsigned bytes + per-row scale: Comfy's int8 packing */
    ST_DTYPE_I32,
    ST_DTYPE_F64,
} st_dtype_t;

typedef struct {
    char name[256];
    st_dtype_t dtype;
    int ndim;
    int64_t shape[8];
    int64_t offset;   /* byte offset into data buffer */
    int64_t size;     /* byte size of tensor data */
} st_tensor_info_t;

typedef struct {
    char *path;
    uint8_t *data;        /* mmap'd file contents */
    int64_t file_size;    /* total file size */
    int64_t data_offset;  /* offset to tensor data (after JSON header) */
    int64_t data_size;    /* size of tensor data region */
    
    st_tensor_info_t *tensors;
    int num_tensors;
    int num_tensors_cap;
    
    /* Windows mmap handles */
#ifdef _WIN32
    void *h_file;
    void *h_map;
    void *resident;   /* H3_RESIDENT_IMAGE: the whole file read once into committed memory */
#endif
} wubumm_st_t;

wubumm_st_t *wubumm_st_open(const char *path);

/* Fault a mapped range in ahead of use. Exported so the block loader can prefetch block N+1 while
 * block N is computing, instead of the accessor prefetching the tensor it is about to read (which
 * measured as a no-op: 198.5 ms/block with H3_PREFETCH_MMAP=1 against 197.7 ms without). */
void wubumm_st_prefetch_range(const void *p, size_t n);
void wubumm_st_close(wubumm_st_t *st);

/* Get raw pointer to tensor data (NULL if not found or wrong dtype) */
const void *wubumm_st_get_raw(wubumm_st_t *st, const char *name, st_dtype_t expected_dtype);

/* Get tensor info */
const st_tensor_info_t *wubumm_st_find(wubumm_st_t *st, const char *name);

/* Read a `<layer>.comfy_quant` JSON blob and return 1 only if it sets `key` to true.
 *
 * WHY THIS EXISTS: ComfyUI stores per-module quantisation options as a UTF-8 JSON blob in a
 * uint8 tensor (`<module>.comfy_quant`). The H3 loader used to infer ConvRot from that tensor's
 * mere EXISTENCE - but the marker travels with the weights, so a checkpoint quantised from plain
 * F16 linears still carries one. Measured on minimax_h3_pi2step_i8.safetensors: all 200 markers
 * are 72 bytes of non-JSON binary, its int8 weights are NOT rotated (dequantised they match the
 * F16 checkpoint at cos 0.999896275), and un-rotating them anyway drove the model to cos 0.0615
 * on that layer. Reading the option instead of assuming it is the difference between those two.
 *
 * Returns 0 when the tensor is missing, unreadable, or not valid JSON - the safe default, because
 * a wrong un-rotation is catastrophic while a missing one is merely a no-op on some checkpoints. */
int wubumm_st_comfy_quant_flag(wubumm_st_t *st, const char *layer, const char *key);

/* Convenience: get as float32 (converts from f16/bf16/i8/f32) */
/* Exact bf16->f32 widening (bit shift). Bit-identical to a scalar loop for all 65536 inputs. */
/* Zero-copy BF16 tensor view (points into the mapping; do not free). NULL if absent/not BF16. */
const uint16_t *wubumm_st_get_bf16_raw(wubumm_st_t *st, const char *name, int64_t *out_count);

void wubumm_bf16_to_f32_bulk(const uint16_t *src, float *out, int64_t count);

float *wubumm_st_get_f32(wubumm_st_t *st, const char *name, int64_t *out_count);

/* Convenience: get raw int8 data + convert to f32 buffer you provide */
int wubumm_st_get_i8_as_f32(wubumm_st_t *st, const char *name, float *out, int64_t count);

/* Convenience: get raw f16 data + convert to f32 */
/* Page-fault-parallel copy (striped memcpy across threads): serial reads of the mapping
 * fault one page at a time; disjoint-range threads fault independently and reach
 * multiple GB/s. Destination byte-identical. H3_WLOAD_PF=<n> stripes (default 4). */
void wubumm_st_copy_pf(void *dst, const void *src, size_t bytes);
int wubumm_st_get_f16_as_f32(wubumm_st_t *st, const char *name, float *out, int64_t count);

/* Convenience: get raw bf16 data + convert to f32 */
int wubumm_st_get_bf16_as_f32(wubumm_st_t *st, const char *name, float *out, int64_t count);

/* Get f32 directly (no conversion) */
int wubumm_st_get_f32_direct(wubumm_st_t *st, const char *name, float *out, int64_t count);

/* Zero-copy fp16 view straight out of the mmap. Returns NULL when the tensor is not F16.
 * Use this instead of st_get_f32 for weights the GPU will consume as half: widening f16->f32 and then packing
 * f32->f16 again is two conversions to end up where the file already was (measured: it made the weight stage
 * slower than not converting at all). Do not free the returned pointer -- it aliases the mapping. */
const uint16_t *wubumm_st_get_f16_raw(wubumm_st_t *st, const char *name, int64_t *out_count);

/* List all tensor names (for debugging) */
void wubumm_st_list(wubumm_st_t *st);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_SAFETENSORS_H */
