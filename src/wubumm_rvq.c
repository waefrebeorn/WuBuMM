/*
 * wubumm_rvq.c - WuBuMM engine: Residual Vector Quantizer for Music3.
 * C11 implementation.
 *
 * Architecture (from MiniMax Music3 docs):
 *   8 layers of RVQ:
 *     Layer 0: 16,384 codebook entries (core semantics)
 *     Layers 1-7: 1,024 codebook entries each (residual detail)
 *   Codebook vector dimension: 64 (matching Flow-VAE latent channels)
 *
 * Usage:
 *   1. Train: rvq_train() on collected Flow-VAE latents
 *   2. Encode: rvq_quantize() -> 8 integer codes per frame
 *   3. Decode: rvq_dequantize() -> reconstructed 64-dim latent
 */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdio.h>
#include "wubumm_rvq.h"

/* ---- Create / Destroy ---- */
rvq_t *rvq_create(void) {
    rvq_t *rvq = (rvq_t *)calloc(1, sizeof(rvq_t));
    rvq->dim = RVQ_DIM;
    rvq->num_codes[0] = RVQ_CODES_LAYER0;
    for (int i = 1; i < RVQ_NUM_LAYERS; i++)
        rvq->num_codes[i] = RVQ_CODES_REST;

    for (int l = 0; l < RVQ_NUM_LAYERS; l++) {
        rvq->codebook[l] = (float *)calloc((size_t)rvq->num_codes[l] * RVQ_DIM, sizeof(float));
        rvq->ema_count[l] = (float *)calloc(rvq->num_codes[l], sizeof(float));
        rvq->ema_sum[l] = (float *)calloc((size_t)rvq->num_codes[l] * RVQ_DIM, sizeof(float));
    }
    return rvq;
}

void rvq_destroy(rvq_t *rvq) {
    if (!rvq) return;
    for (int l = 0; l < RVQ_NUM_LAYERS; l++) {
        free(rvq->codebook[l]);
        free(rvq->ema_count[l]);
        free(rvq->ema_sum[l]);
    }
    free(rvq);
}

/* ---- Initialize codebooks with random data points ---- */
void rvq_init_random(rvq_t *rvq, const float *latents, int num_frames) {
    /* Random initialization from data points */
    for (int l = 0; l < RVQ_NUM_LAYERS; l++) {
        int n = rvq->num_codes[l];
        /* Pick n random frames as initial codebook entries */
        for (int i = 0; i < n; i++) {
            int idx = (int)((float)rand() / RAND_MAX * num_frames);
            if (idx >= num_frames) idx = num_frames - 1;
            memcpy(rvq->codebook[l] + i * RVQ_DIM,
                   latents + idx * RVQ_DIM,
                   RVQ_DIM * sizeof(float));
        }
    }
}

/* ---- Nearest codebook entry search ---- */
static int nearest_code(const float *vec, const float *codebook, int num_codes, int dim) {
    float min_dist = FLT_MAX;
    int min_idx = 0;
    for (int i = 0; i < num_codes; i++) {
        float dist = 0;
        for (int d = 0; d < dim; d++) {
            float diff = vec[d] - codebook[i * dim + d];
            dist += diff * diff;
        }
        if (dist < min_dist) {
            min_dist = dist;
            min_idx = i;
        }
    }
    return min_idx;
}

/* ---- Quantize: latent [dim, T] -> codes [num_layers, T] ---- */
void rvq_quantize(rvq_t *rvq, const float *latent, int *codes, int T) {
    for (int t = 0; t < T; t++) {
        const float *z = latent + t * RVQ_DIM;
        float residual[RVQ_DIM];
        memcpy(residual, z, RVQ_DIM * sizeof(float));

        for (int l = 0; l < RVQ_NUM_LAYERS; l++) {
            int idx = nearest_code(residual, rvq->codebook[l], rvq->num_codes[l], RVQ_DIM);
            codes[l * T + t] = idx;
            /* Subtract codeword */
            for (int d = 0; d < RVQ_DIM; d++)
                residual[d] -= rvq->codebook[l][idx * RVQ_DIM + d];
        }
    }
}

/* ---- Dequantize: codes [num_layers, T] -> latent [dim, T] ---- */
void rvq_dequantize(rvq_t *rvq, const int *codes, float *latent, int T) {
    for (int t = 0; t < T; t++) {
        float *z = latent + t * RVQ_DIM;
        memset(z, 0, RVQ_DIM * sizeof(float));
        for (int l = 0; l < RVQ_NUM_LAYERS; l++) {
            int idx = codes[l * T + t];
            for (int d = 0; d < RVQ_DIM; d++)
                z[d] += rvq->codebook[l][idx * RVQ_DIM + d];
        }
    }
}

/* ---- K-means training for one layer ---- */
static void kmeans_train(float *codebook, float *ema_count, float *ema_sum,
                         int num_codes, int dim,
                         const float *data, int num_frames, int max_iter) {
    /* EMA-based k-means (VQ-VAE style) */
    float decay = 0.99f;

    for (int iter = 0; iter < max_iter; iter++) {
        /* Reset EMA */
        memset(ema_count, 0, num_codes * sizeof(float));
        memset(ema_sum, 0, (size_t)num_codes * dim * sizeof(float));

        /* Assign points to nearest centroid and accumulate */
        for (int t = 0; t < num_frames; t++) {
            const float *vec = data + t * dim;
            int idx = nearest_code(vec, codebook, num_codes, dim);
            ema_count[idx]++;
            for (int d = 0; d < dim; d++)
                ema_sum[idx * dim + d] += vec[d];
        }

        /* Update centroids with EMA */
        for (int i = 0; i < num_codes; i++) {
            if (ema_count[i] > 0) {
                float inv_count = 1.0f / ema_count[i];
                for (int d = 0; d < dim; d++) {
                    float new_val = ema_sum[i * dim + d] * inv_count;
                    codebook[i * dim + d] = decay * codebook[i * dim + d] + (1.0f - decay) * new_val;
                }
            }
        }

        /* Handle dead codes: replace with random data point */
        for (int i = 0; i < num_codes; i++) {
            if (ema_count[i] < 0.5f) {
                int rand_idx = (int)((float)rand() / RAND_MAX * num_frames);
                if (rand_idx >= num_frames) rand_idx = num_frames - 1;
                memcpy(codebook + i * dim, data + rand_idx * dim, dim * sizeof(float));
            }
        }
    }
}

/* ---- Train all RVQ layers ---- */
void rvq_train(rvq_t *rvq, const float *latents, int num_frames, int iterations) {
    float *residual = (float *)malloc((size_t)num_frames * RVQ_DIM * sizeof(float));
    if (!residual) return;

    /* Copy latents as initial residual */
    memcpy(residual, latents, (size_t)num_frames * RVQ_DIM * sizeof(float));

    for (int l = 0; l < RVQ_NUM_LAYERS; l++) {
        printf("Training RVQ layer %d (%d codes)...\n", l, rvq->num_codes[l]);

        /* Train k-means on current residual */
        kmeans_train(rvq->codebook[l], rvq->ema_count[l], rvq->ema_sum[l],
                     rvq->num_codes[l], RVQ_DIM,
                     residual, num_frames, iterations);

        /* Compute new residual: subtract quantized codewords */
        for (int t = 0; t < num_frames; t++) {
            int idx = nearest_code(residual + t * RVQ_DIM, rvq->codebook[l],
                                   rvq->num_codes[l], RVQ_DIM);
            for (int d = 0; d < RVQ_DIM; d++)
                residual[t * RVQ_DIM + d] -= rvq->codebook[l][idx * RVQ_DIM + d];
        }

        /* Report residual norm */
        float avg_norm = 0;
        for (int i = 0; i < num_frames * RVQ_DIM; i++)
            avg_norm += residual[i] * residual[i];
        avg_norm = sqrtf(avg_norm / (num_frames * RVQ_DIM));
        printf("  Layer %d done. Avg residual norm: %.6f\n", l, avg_norm);
    }

    free(residual);
}

/* ---- Compute reconstruction error ---- */
float rvq_compute_error(rvq_t *rvq, const float *latents, int T) {
    int *codes = (int *)malloc((size_t)RVQ_NUM_LAYERS * T * sizeof(int));
    float *recon = (float *)malloc((size_t)T * RVQ_DIM * sizeof(float));
    if (!codes || !recon) { free(codes); free(recon); return -1.0f; }

    rvq_quantize(rvq, latents, codes, T);
    rvq_dequantize(rvq, codes, recon, T);

    float mse = 0;
    for (int i = 0; i < T * RVQ_DIM; i++) {
        float diff = latents[i] - recon[i];
        mse += diff * diff;
    }
    mse /= (T * RVQ_DIM);

    free(codes);
    free(recon);
    return sqrtf(mse);
}
