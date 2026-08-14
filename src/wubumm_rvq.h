/*
 * wubumm_rvq.h - WuBuMM engine: Residual Vector Quantizer for Music3.
 */
#ifndef WUBUMM_RVQ_H
#define WUBUMM_RVQ_H

#define RVQ_NUM_LAYERS      8
#define RVQ_DIM             64
#define RVQ_CODES_LAYER0    16384
#define RVQ_CODES_REST      1024

typedef struct rvq {
    float *codebook[RVQ_NUM_LAYERS];
    int num_codes[RVQ_NUM_LAYERS];
    int dim;
    float *ema_count[RVQ_NUM_LAYERS];
    float *ema_sum[RVQ_NUM_LAYERS];
} rvq_t;

rvq_t *rvq_create(void);
void rvq_destroy(rvq_t *rvq);
void rvq_init_random(rvq_t *rvq, const float *latents, int num_frames);
void rvq_train(rvq_t *rvq, const float *latents, int num_frames, int iterations);
void rvq_quantize(rvq_t *rvq, const float *latent, int *codes, int T);
void rvq_dequantize(rvq_t *rvq, const int *codes, float *latent, int T);
float rvq_compute_error(rvq_t *rvq, const float *latents, int T);

#endif /* WUBUMM_RVQ_H */
