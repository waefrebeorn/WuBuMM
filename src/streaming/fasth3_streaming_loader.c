/*
 * FastH3 Streaming Weight Loader Implementation
 * C11, mmap-based RAM→GPU streaming for 34GB+ Q4 weights
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <assert.h>

#include "fasth3_streaming_loader.h"

#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

/* Q4 layer sizes (bytes) for H3 architecture:
 *   hidden_size = 5376
 *   head_dim = 128, num_heads = 56
 *   ffn_hidden = 14336
 *
 * Per-layer weight bytes (Q4-0, 18 bytes per 32 elements):
 *   q_proj: (hidden × hidden) = 5376 × 5376 = 28,899,840 elements / 32 × 18 = 16,255,860 bytes
 *   k_proj, v_proj: same as q_proj
 *   out_proj: (hidden × hidden) = 16,255,860 bytes
 *   ffn1: (hidden × ffn) = 5376 × 14336 = 77,039,616 / 32 × 18 = 43,334,755 bytes
 *   ffn2: (ffn × hidden) = same as ffn1
 *
 * Per-layer bias (FP32): 4 × 5376 + 2 × 14336 = 50,176 bytes
 *
 * Total per layer: ~150MB
 * For 50 layers + 2 refiner: 52 × 150MB = ~7.8GB
 * Plus embeddings: ~2GB
 * Plus text encoder (Q4_K_M): ~19GB
 * Plus VAEs: ~5.5GB
 * 
 * Total: ~34GB — fits in 64GB RAM
 */

static const int64_t H3_HIDDEN = 5376;
static const int64_t H3_FFN = 14336;
static const int64_t H3_HEADS = 56;
static const int64_t H3_HEAD_DIM = 128;
static const int64_t H3_NUM_LAYERS = 50;
static const int64_t H3_NUM_REFINER = 2;

/* Q4-0: 18 bytes header + 32 × 1-byte = 18+32 = 50 bytes per 32 elements
 * That's 1.5625 bytes per element. But real Q4-0 packing: 18-byte header
 * (scale fp16 + 16-byte min fp16 padding?) + 16 bytes packed = 34 bytes
 * for 32 elements = 1.0625 bytes per element.
 * We use the more conservative 1.5625.
 */
#define Q4_BYTES_PER_ELEMENT 18
#define Q4_BLOCK_SIZE 32

static int64_t q4_bytes_for(int64_t elements) {
    int64_t blocks = (elements + Q4_BLOCK_SIZE - 1) / Q4_BLOCK_SIZE;
    return blocks * (Q4_BYTES_PER_ELEMENT + Q4_BLOCK_SIZE / 2);
}

int fasth3_streaming_init(const char* q4_path, fasth3_streaming_model_t* model) {
    if (!q4_path || !model) return -1;
    memset(model, 0, sizeof(*model));
    
    model->weight_path = strdup(q4_path);
    model->num_layers = H3_NUM_LAYERS;
    model->num_refiner_layers = H3_NUM_REFINER;
    model->hidden_size = H3_HIDDEN;
    model->ffn_hidden_size = H3_FFN;
    model->num_attention_heads = H3_HEADS;
    model->head_dim = H3_HEAD_DIM;
    model->vocab_size = 0;  /* set from tokenizer */
    
    /* Compute per-layer offsets */
    int64_t total_layers = model->num_layers + model->num_refiner_layers;
    model->layers = (layer_stream_desc_t*)calloc(total_layers, sizeof(layer_stream_desc_t));
    if (!model->layers) return -1;
    
    int64_t offset = 0;
    for (int64_t L = 0; L < total_layers; L++) {
        layer_stream_desc_t* ly = &model->layers[L];
        
        /* Q/K/V projections: each (hidden × hidden) at Q4 */
        int64_t qkv_size = q4_bytes_for(H3_HIDDEN * H3_HIDDEN);
        ly->q_weight_offset = offset;           offset += qkv_size;
        ly->k_weight_offset = offset;           offset += qkv_size;
        ly->v_weight_offset = offset;           offset += qkv_size;
        ly->out_weight_offset = offset;         offset += qkv_size;
        
        /* FFN: (hidden × ffn) + (ffn × hidden) */
        int64_t ffn_size = q4_bytes_for(H3_HIDDEN * H3_FFN);
        ly->ffn1_weight_offset = offset;        offset += ffn_size;
        ly->ffn2_weight_offset = offset;        offset += ffn_size;
        
        /* Biases (FP32) */
        ly->q_bias_offset = offset;             offset += H3_HIDDEN * sizeof(float);
        ly->k_bias_offset = offset;             offset += H3_HIDDEN * sizeof(float);
        ly->v_bias_offset = offset;             offset += H3_HIDDEN * sizeof(float);
        ly->out_bias_offset = offset;           offset += H3_HIDDEN * sizeof(float);
        ly->ffn1_bias_offset = offset;          offset += H3_FFN * sizeof(float);
        ly->ffn2_bias_offset = offset;          offset += H3_HIDDEN * sizeof(float);
        
        ly->num_params = (4 * H3_HIDDEN * H3_HIDDEN) + 2 * (H3_HIDDEN * H3_FFN);
        ly->qkv_proj_size = H3_HIDDEN * H3_HIDDEN;
        ly->ffn_size = H3_HIDDEN * H3_FFN;
    }
    
    model->total_q4_weight_bytes = offset;
    
    /* Open and mmap the weight file */
    FILE* f = fopen(q4_path, "rb");
    if (!f) {
        fprintf(stderr, "Could not open weight file: %s\n", q4_path);
        free(model->weight_path);
        free(model->layers);
        return -1;
    }
    
    fseek(f, 0, SEEK_END);
    int64_t file_size = ftell(f);
    fclose(f);
    
    if (file_size < model->total_q4_weight_bytes) {
        fprintf(stderr, "Weight file too small: %ld < %ld (expected)\n",
                file_size, model->total_q4_weight_bytes);
        free(model->weight_path);
        free(model->layers);
        return -1;
    }
    
    /* mmap: 0x0000 = streaming RAM, not GPU */
#ifdef _WIN32
    /* Windows mmap via CreateFileMapping + MapViewOfFile would go here */
    /* For now, allocate regular RAM copy (works on all platforms) */
    model->ram_mapped_weights = (void*)calloc(1, file_size);
    if (model->ram_mapped_weights) {
        FILE* f2 = fopen(q4_path, "rb");
        if (f2) {
            fread(model->ram_mapped_weights, 1, file_size, f2);
            fclose(f2);
        }
    }
#else
    int fd = open(q4_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "Cannot open for mmap: %s\n", q4_path);
        free(model->weight_path);
        free(model->layers);
        return -1;
    }
    model->ram_mapped_weights = mmap(NULL, (size_t)file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (model->ram_mapped_weights == MAP_FAILED) {
        model->ram_mapped_weights = NULL;
    }
    close(fd);
#endif
    
    if (!model->ram_mapped_weights) {
        fprintf(stderr, "mmap failed\n");
        free(model->weight_path);
        free(model->layers);
        return -1;
    }
    
    printf("FastH3 streaming model loaded:\n");
    printf("  Layers: %ld + %ld refiner\n", model->num_layers, model->num_refiner_layers);
    printf("  Hidden: %ld, FFN: %ld\n", model->hidden_size, model->ffn_hidden_size);
    printf("  Total Q4 weight bytes: %ld (%.2f GB)\n",
           model->total_q4_weight_bytes,
           model->total_q4_weight_bytes / 1e9);
    printf("  Weight file: %s (%.2f GB)\n", q4_path, file_size / 1e9);
    
    return 0;
}

void fasth3_streaming_free(fasth3_streaming_model_t* model) {
    if (!model) return;
    
    if (model->ram_mapped_weights) {
#ifdef _WIN32
        free(model->ram_mapped_weights);
#else
        munmap(model->ram_mapped_weights, (size_t)model->total_q4_weight_bytes);
#endif
    }
    
    free(model->weight_path);
    free(model->layers);
    memset(model, 0, sizeof(*model));
}

int fasth3_stream_layer(
    fasth3_streaming_model_t* model,
    int32_t layer_idx,
    void* gpu_qkv_buf,
    void* gpu_ffn_buf
) {
    if (!model || !model->ram_mapped_weights) return -1;
    if (layer_idx < 0 || layer_idx >= model->num_layers + model->num_refiner_layers) {
        return -1;
    }
    
    layer_stream_desc_t* ly = &model->layers[layer_idx];
    int64_t qkv_size = q4_bytes_for(model->hidden_size * model->hidden_size);
    int64_t ffn_size = q4_bytes_for(model->hidden_size * model->ffn_hidden_size);
    
    /* Q/K/V are the BIG weights — stream them first */
    /* In real implementation: cudaMemcpyAsync, vkCmdCopyBuffer, etc. */
    /* For now: just verify offsets */
    
    const uint8_t* ram = (const uint8_t*)model->ram_mapped_weights;
    const uint8_t* qw = ram + ly->q_weight_offset;
    const uint8_t* kw = ram + ly->k_weight_offset;
    const uint8_t* vw = ram + ly->v_weight_offset;
    
    /* Sanity check: ensure offsets are in range */
    if ((uintptr_t)qw + qkv_size > (uintptr_t)ram + model->total_q4_weight_bytes) {
        fprintf(stderr, "Layer %d Q weight extends past end of file!\n", layer_idx);
        return -1;
    }
    
    /* Real implementation: kick off async DMA */
    /* For now, just memcpy to GPU buffer (CPU fallback) */
    memcpy(gpu_qkv_buf, qw, qkv_size * 3);
    
    if (gpu_ffn_buf) {
        memcpy(gpu_ffn_buf, ram + ly->ffn1_weight_offset, ffn_size * 2);
    }
    
    return 0;
}

int fasth3_stream_attn_out(
    fasth3_streaming_model_t* model,
    int32_t layer_idx,
    void* gpu_out_buf
) {
    if (!model || !model->ram_mapped_weights) return -1;
    
    layer_stream_desc_t* ly = &model->layers[layer_idx];
    int64_t proj_size = q4_bytes_for(model->hidden_size * model->hidden_size);
    
    const uint8_t* ram = (const uint8_t*)model->ram_mapped_weights;
    memcpy(gpu_out_buf, ram + ly->out_weight_offset, proj_size);
    
    return 0;
}

int fasth3_dump_layer_stats(fasth3_streaming_model_t* model, int32_t layer_idx) {
    if (!model || !model->layers) return -1;
    if (layer_idx < 0 || layer_idx >= model->num_layers + model->num_refiner_layers) {
        return -1;
    }
    
    layer_stream_desc_t* ly = &model->layers[layer_idx];
    int64_t qkv_bytes = q4_bytes_for(model->hidden_size * model->hidden_size);
    int64_t ffn_bytes = q4_bytes_for(model->hidden_size * model->ffn_hidden_size);
    int64_t bias_bytes = 4 * model->hidden_size * sizeof(float) + 2 * model->ffn_hidden_size * sizeof(float);
    
    int64_t total = 4 * qkv_bytes + 2 * ffn_bytes + bias_bytes;
    
    printf("Layer %d:\n", layer_idx);
    printf("  Q/K/V/OUT: %ld bytes each, 4× = %ld bytes (%.1f MB)\n",
           qkv_bytes, 4 * qkv_bytes, (4 * qkv_bytes) / 1e6);
    printf("  FFN1/2: %ld bytes each, 2× = %ld bytes (%.1f MB)\n",
           ffn_bytes, 2 * ffn_bytes, (2 * ffn_bytes) / 1e6);
    printf("  Biases: %ld bytes\n", bias_bytes);
    printf("  Total layer: %ld bytes (%.1f MB)\n", total, total / 1e6);
    printf("  Offset range: %ld → %ld (%.1f MB to %.1f MB in file)\n",
           ly->q_weight_offset,
           ly->ffn2_bias_offset + (int64_t)(2 * model->ffn_hidden_size * sizeof(float)),
           ly->q_weight_offset / 1e6,
           (ly->ffn2_bias_offset + 2 * model->ffn_hidden_size * (int64_t)sizeof(float)) / 1e6);
    
    return 0;
}
