/*
 * wubumm_rvq_quantizer.c - WuBuMM runtime RVQ quantizer/dequantizer.
 *
 * Inference-only: loads pre-trained codebooks, runs quantize/dequantize.
 * Brute-force L2 search with early termination (partial-distance pruning).
 *
 * Build:
 *   gcc -Wall -Wextra -std=c11 -O2 -ffast-math -mavx2 -mfma -I src \
 *       wubumm_rvq_quantizer.c tools/rvq_quantizer_main.c \
 *       -o build/wubumm_rvq_quantizer.exe -lm
 */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdio.h>
#include "wubumm_rvq_quantizer.h"

/* ---- Load codebooks from binary file ---- */
int rvq_load_codebook(rvq_quantizer_t *rq, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[rvq] Cannot open %s\n", path);
        return -1;
    }

    rvq_file_header_t hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1) {
        fprintf(stderr, "[rvq] Failed to read header\n");
        fclose(f);
        return -1;
    }

    if (hdr.magic != RVQ_MAGIC) {
        fprintf(stderr, "[rvq] Bad magic: 0x%08X (expected 0x%08X)\n",
                hdr.magic, RVQ_MAGIC);
        fclose(f);
        return -1;
    }

    if (hdr.version != RVQ_VERSION) {
        fprintf(stderr, "[rvq] Bad version: %u (expected %u)\n",
                hdr.version, RVQ_VERSION);
        fclose(f);
        return -1;
    }

    if (hdr.num_layers != RVQ_NUM_LAYERS || hdr.dim != RVQ_DIM) {
        fprintf(stderr, "[rvq] Bad header: %u layers, %u dim (expected %d, %d)\n",
                hdr.num_layers, hdr.dim, RVQ_NUM_LAYERS, RVQ_DIM);
        fclose(f);
        return -1;
    }

    rq->dim = hdr.dim;
    for (int l = 0; l < RVQ_NUM_LAYERS; l++) {
        rq->num_codes[l] = (int)hdr.codebook_sizes[l];
        size_t count = (size_t)rq->num_codes[l] * rq->dim;
        rq->codebook[l] = (float *)malloc(count * sizeof(float));
        if (!rq->codebook[l]) {
            fprintf(stderr, "[rvq] OOM allocating layer %d (%d codes)\n",
                    l, rq->num_codes[l]);
            for (int j = 0; j < l; j++) free(rq->codebook[j]);
            fclose(f);
            return -1;
        }
        size_t nread = fread(rq->codebook[l], sizeof(float), count, f);
        if (nread != count) {
            fprintf(stderr, "[rvq] Short read layer %d: %zu / %zu floats\n",
                    l, nread, count);
            for (int j = 0; j <= l; j++) free(rq->codebook[j]);
            fclose(f);
            return -1;
        }
    }

    fclose(f);
    rq->loaded = 1;
    printf("[rvq] Loaded codebooks from %s\n", path);
    printf("[rvq]   dim=%d, layers=%d\n", rq->dim, RVQ_NUM_LAYERS);
    for (int l = 0; l < RVQ_NUM_LAYERS; l++)
        printf("[rvq]   layer %d: %d codes\n", l, rq->num_codes[l]);
    return 0;
}

/* ---- Nearest code with early termination ---- */
static inline int nearest_code_et(const float *vec, const float *codebook,
                                  int num_codes, int dim) {
    float min_dist = FLT_MAX;
    int min_idx = 0;

    for (int i = 0; i < num_codes; i++) {
        const float *cb = codebook + (size_t)i * dim;
        float dist = 0.0f;

        /* Compute partial L2; abort once it exceeds best.
         * Unroll by 8 since dim=64 is a multiple of 8. */
        for (int d = 0; d < dim; d += 8) {
            float diff0 = vec[d]     - cb[d];
            float diff1 = vec[d + 1] - cb[d + 1];
            float diff2 = vec[d + 2] - cb[d + 2];
            float diff3 = vec[d + 3] - cb[d + 3];
            dist += diff0 * diff0 + diff1 * diff1 + diff2 * diff2 + diff3 * diff3;
            if (dist >= min_dist) goto next_code;

            float diff4 = vec[d + 4] - cb[d + 4];
            float diff5 = vec[d + 5] - cb[d + 5];
            float diff6 = vec[d + 6] - cb[d + 6];
            float diff7 = vec[d + 7] - cb[d + 7];
            dist += diff4 * diff4 + diff5 * diff5 + diff6 * diff6 + diff7 * diff7;
            if (dist >= min_dist) goto next_code;
        }

        min_dist = dist;
        min_idx = i;
        if (dist == 0.0f) break;  /* exact match */

    next_code:;
    }
    return min_idx;
}

/* ---- Quantize one latent vector ---- */
void rvq_quantize(const rvq_quantizer_t *rq, const float *latent, int *codes) {
    float residual[RVQ_DIM];
    memcpy(residual, latent, RVQ_DIM * sizeof(float));

    for (int l = 0; l < RVQ_NUM_LAYERS; l++) {
        int idx = nearest_code_et(residual, rq->codebook[l], rq->num_codes[l], rq->dim);
        codes[l] = idx;
        const float *cb = rq->codebook[l] + (size_t)idx * rq->dim;
        for (int d = 0; d < RVQ_DIM; d++)
            residual[d] -= cb[d];
    }
}

/* ---- Dequantize one frame ---- */
void rvq_dequantize(const rvq_quantizer_t *rq, const int *codes, float *out) {
    memset(out, 0, RVQ_DIM * sizeof(float));
    for (int l = 0; l < RVQ_NUM_LAYERS; l++) {
        const float *cb = rq->codebook[l] + (size_t)codes[l] * rq->dim;
        for (int d = 0; d < RVQ_DIM; d++)
            out[d] += cb[d];
    }
}

/* ---- Batch quantize (T frames) ---- */
void rvq_quantize_batch(const rvq_quantizer_t *rq, const float *latents,
                        int *codes, int T) {
    for (int t = 0; t < T; t++)
        rvq_quantize(rq, latents + t * RVQ_DIM, codes + t * RVQ_NUM_LAYERS);
}

/* ---- Batch dequantize (T frames) ---- */
void rvq_dequantize_batch(const rvq_quantizer_t *rq, const int *codes,
                          float *out, int T) {
    for (int t = 0; t < T; t++)
        rvq_dequantize(rq, codes + t * RVQ_NUM_LAYERS, out + t * RVQ_DIM);
}

/* ---- Free codebook memory ---- */
void rvq_free(rvq_quantizer_t *rq) {
    if (!rq) return;
    for (int l = 0; l < RVQ_NUM_LAYERS; l++)
        free(rq->codebook[l]);
    memset(rq, 0, sizeof(*rq));
}