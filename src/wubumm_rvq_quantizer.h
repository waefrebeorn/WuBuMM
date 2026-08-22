/*
 * wubumm_rvq_quantizer.h - WuBuMM runtime RVQ quantizer/dequantizer.
 *
 * Inference-only module: loads pre-trained codebooks from a .bin file
 * produced by the Python trainer. No training code.
 *
 * RVQ architecture (Music3):
 *   8 layers, dim=64:
 *     Layer 0:  16,384 codes (14-bit, indices 0..16383)
 *     Layer 1-7: 1,024 codes each (10-bit, indices 0..1023)
 *
 * Codebook binary format (see rvq_load_codebook):
 *   Header: magic(4) | version(4) | num_layers(4) | dim(4) | codebook_sizes[8](32)
 *   Data:   float32 row-major [num_codes * dim] per layer
 */
#ifndef WUBUMM_RVQ_QUANTIZER_H
#define WUBUMM_RVQ_QUANTIZER_H

#define RVQ_NUM_LAYERS      8
#define RVQ_DIM             64
#define RVQ_CODES_LAYER0    16384
#define RVQ_CODES_REST      1024

/* Binary file magic: "wRVQ" = 0x51565277 */
#define RVQ_MAGIC           0x51565277
#define RVQ_VERSION         1

typedef struct {
    float *codebook[RVQ_NUM_LAYERS];  /* codebook[l][i*dim + d] */
    int    num_codes[RVQ_NUM_LAYERS];
    int    dim;
    int    loaded;                    /* 1 after successful load */
} rvq_quantizer_t;

/* ---- Binary file header (shared with Python trainer / test tools) ---- */
typedef struct {
    unsigned int magic;        /* RVQ_MAGIC = 0x51565277 ("wRVQ") */
    unsigned int version;      /* RVQ_VERSION = 1 */
    unsigned int num_layers;   /* 8 */
    unsigned int dim;          /* 64 */
    unsigned int codebook_sizes[RVQ_NUM_LAYERS]; /* {16384,1024,...,1024} */
} rvq_file_header_t;

/*
 * rvq_load_codebook(path):
 *   Load codebooks from binary file. Returns 0 on success, -1 on error.
 */
int rvq_load_codebook(rvq_quantizer_t *rq, const char *path);

/*
 * rvq_quantize(rq, latent, codes):
 *   Quantize one 64-dim latent vector -> 8 integer codes.
 *   codes[0] in [0, 16383], codes[1..7] in [0, 1023].
 *   Uses residual RVQ: each layer quantizes the residual of the previous.
 */
void rvq_quantize(const rvq_quantizer_t *rq, const float *latent, int *codes);

/*
 * rvq_dequantize(rq, codes, out):
 *   Reconstruct 64-dim latent from 8 integer codes (sum of codebook entries).
 */
void rvq_dequantize(const rvq_quantizer_t *rq, const int *codes, float *out);

/*
 * rvq_quantize_batch(rq, latents, codes, T):
 *   Batch version: latents[64*T], codes[8*T] (codes stored layer-major: layer0[T], layer1[T], ...).
 */
void rvq_quantize_batch(const rvq_quantizer_t *rq, const float *latents, int *codes, int T);

/*
 * rvq_dequantize_batch(rq, codes, out, T):
 *   Batch dequantize.
 */
void rvq_dequantize_batch(const rvq_quantizer_t *rq, const int *codes, float *out, int T);

/*
 * rvq_free(rq):
 *   Free allocated codebook memory.
 */
void rvq_free(rvq_quantizer_t *rq);

#endif /* WUBUMM_RVQ_QUANTIZER_H */