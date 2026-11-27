/*
 * FastH3 Streaming Weight Loader
 * 
 * Loads 34GB Q4 weights from system RAM → GPU per-layer streaming
 * Target: 8GB Turing GPU (VRAM too small for full weights)
 * 
 * Strategy:
 *   1. Pre-load Q4 weights into system RAM (mmap)
 *   2. For each layer: DMA Q/K/V weights from RAM to GPU
 *   3. Launch attention + MLP, read back only if needed
 *   4. Stream entire model through without OOM
 */

#ifndef FASTH3_STREAMING_LOADER_H
#define FASTH3_STREAMING_LOADER_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Q4 weight block format for streaming */
typedef struct {
    uint8_t packed;      /* 4-bit weights: 2 per byte */
} q4_block_t;

/* Layer descriptor for streaming */
typedef struct {
    int64_t q_weight_offset;    /* byte offset in RAM */
    int64_t k_weight_offset;
    int64_t v_weight_offset;
    int64_t out_weight_offset;
    int64_t ffn1_weight_offset;
    int64_t ffn2_weight_offset;
    
    int64_t q_bias_offset;
    int64_t k_bias_offset;
    int64_t v_bias_offset;
    int64_t out_bias_offset;
    int64_t ffn1_bias_offset;
    int64_t ffn2_bias_offset;
    
    int32_t num_params;         /* total FP32 params in this layer */
    int32_t qkv_proj_size;      /* hidden_size * 3 * head_dim for QKV */
    int32_t ffn_size;           /* hidden_size * 4 * 4 for FFN */
} layer_stream_desc_t;

/* FastH3 model descriptor */
typedef struct {
    int64_t num_layers;           /* 50 DiT layers in H3 */
    int64_t num_refiner_layers;   /* 2 extra refiner layers */
    int64_t hidden_size;          /* 5376 */
    int64_t ffn_hidden_size;      /* 14336 */
    int64_t num_attention_heads;   /* 56 */
    int64_t head_dim;             /* 128 */
    int64_t vocab_size;           /* text encoder vocab */
    
    int64_t total_q4_weight_bytes;  /* ~34GB for Q4-0 */
    char*   weight_path;
    void*   ram_mapped_weights;     /* mmap'd RAM, not GPU */
    
    layer_stream_desc_t* layers;    /* [num_layers + refiner] layer descriptors */
} fasth3_streaming_model_t;

/* Initialize streaming model from Q4 weight file */
int fasth3_streaming_init(const char* q4_path, fasth3_streaming_model_t* model);

/* Free all resources */
void fasth3_streaming_free(fasth3_streaming_model_t* model);

/* 
 * Stream a single layer's weights to GPU
 * Returns GPU pointer to weight buffer (ready for GEMM)
 */
int fasth3_stream_layer(
    fasth3_streaming_model_t* model,
    int32_t layer_idx,
    void* gpu_qkv_buf,    /* pre-allocated GPU buffer */
    void* gpu_ffn_buf
);

/* 
 * Stream attention output weights (GPU→GPU, no RAM round-trip)
 */
int fasth3_stream_attn_out(
    fasth3_streaming_model_t* model,
    int32_t layer_idx,
    void* gpu_out_buf
);

/* Dump layer weights for debugging */
int fasth3_dump_layer_stats(fasth3_streaming_model_t* model, int32_t layer_idx);

#ifdef __cplusplus
}
#endif

#endif /* FASTH3_STREAMING_LOADER_H */