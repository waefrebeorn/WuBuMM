/*
 * wubumm_cond_enc.c — Music3 Condition Encoder.
 *
 * Projects per-frame hidden states onto the Flow-VAE latent timeline.
 * 1. Softmax mix of 8 hidden layers (LLM + 7 depth decoder) → [batch, 4096, frames]
 * 2. Conv1d (kernel=3, pad=1): [batch, 4096, frames] → [batch, 2048, frames]
 * 3. Nearest-neighbor interpolation to latent frame rate
 *
 * Input:  hidden[frames][NUM_LAYERS * HIDDEN_DIM] (frame-major, layers concatenated)
 * Output: out[latent_frames][OUT_DIM]
 */
#include "wubumm_cond_enc.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define NUM_LAYERS 8
#define HIDDEN_DIM 4096
#define OUT_DIM 2048
#define CONV_K 3

struct wubumm_cond_enc {
    float layer_weight_logits[NUM_LAYERS];
    float layer_scale;
    /* Conv1d weight: [OUT_DIM, HIDDEN_DIM, CONV_K] */
    float *proj_weight;
    float proj_bias[OUT_DIM];
};

wubumm_cond_enc_t *wubumm_cond_enc_create(const char *weight_dir) {
    wubumm_cond_enc_t *enc = (wubumm_cond_enc_t*)calloc(1, sizeof(wubumm_cond_enc_t));
    if (!enc) return NULL;
    
    char path[1024];
    FILE *f;
    
    snprintf(path, sizeof(path), "%s/layer_weight_logits.bin", weight_dir);
    f = fopen(path, "rb");
    if (!f) { free(enc); return NULL; }
    fread(enc->layer_weight_logits, sizeof(float), NUM_LAYERS, f);
    fclose(f);
    
    snprintf(path, sizeof(path), "%s/layer_scale.bin", weight_dir);
    f = fopen(path, "rb");
    if (!f) { free(enc); return NULL; }
    fread(&enc->layer_scale, sizeof(float), 1, f);
    fclose(f);
    
    /* proj.weight: [OUT_DIM, HIDDEN_DIM, CONV_K] = [2048, 4096, 3] floats */
    enc->proj_weight = (float*)malloc(OUT_DIM * HIDDEN_DIM * CONV_K * sizeof(float));
    snprintf(path, sizeof(path), "%s/proj_weight.bin", weight_dir);
    f = fopen(path, "rb");
    if (!f) { free(enc->proj_weight); free(enc); return NULL; }
    fread(enc->proj_weight, sizeof(float), OUT_DIM * HIDDEN_DIM * CONV_K, f);
    fclose(f);
    
    snprintf(path, sizeof(path), "%s/proj_bias.bin", weight_dir);
    f = fopen(path, "rb");
    if (!f) { free(enc->proj_weight); free(enc); return NULL; }
    fread(enc->proj_bias, sizeof(float), OUT_DIM, f);
    fclose(f);
    
    return enc;
}

void wubumm_cond_enc_destroy(wubumm_cond_enc_t *enc) {
    if (enc) { free(enc->proj_weight); free(enc); }
}

void wubumm_cond_enc_forward(wubumm_cond_enc_t *enc, const float *hidden,
                              float *out, int num_frames) {
    /* Compute softmax weights */
    float weights[NUM_LAYERS];
    float max_logit = enc->layer_weight_logits[0];
    for (int i = 1; i < NUM_LAYERS; i++)
        if (enc->layer_weight_logits[i] > max_logit) max_logit = enc->layer_weight_logits[i];
    float sum = 0;
    for (int i = 0; i < NUM_LAYERS; i++) {
        weights[i] = expf(enc->layer_weight_logits[i] - max_logit);
        sum += weights[i];
    }
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < NUM_LAYERS; i++) weights[i] *= inv_sum;
    
    /* Compute latent_length */
    int latent_length = (int)(num_frames * 44100.0 / 24000.0 * 960.0 / 512.0);
    if (latent_length < 1) latent_length = 1;
    
    /* Mixed buffer: [HIDDEN_DIM][num_frames] */
    float *mixed = (float*)malloc(HIDDEN_DIM * num_frames * sizeof(float));
    
    /* Step 1: Mix layers */
    /* hidden[frame * (NUM_LAYERS * HIDDEN_DIM) + layer * HIDDEN_DIM + dim] */
    for (int t = 0; t < num_frames; t++) {
        const float *frame_ptr = hidden + t * (NUM_LAYERS * HIDDEN_DIM);
        float *mixed_row = mixed + t * HIDDEN_DIM;
        for (int d = 0; d < HIDDEN_DIM; d++) {
            float val = 0;
            for (int l = 0; l < NUM_LAYERS; l++) {
                val += weights[l] * frame_ptr[l * HIDDEN_DIM + d];
            }
            mixed_row[d] = val * enc->layer_scale;
        }
    }
    
    /* Step 2: Conv1d (kernel=3, pad=1) along time dimension */
    /* out[oc, t] = sum_{ic, k} weight[oc, ic, k] * mixed[ic, t + k - 1] + bias[oc] */
    for (int t = 0; t < num_frames; t++) {
        for (int oc = 0; oc < OUT_DIM; oc++) {
            float sum_val = enc->proj_bias[oc];
            for (int ic = 0; ic < HIDDEN_DIM; ic++) {
                for (int k = 0; k < CONV_K; k++) {
                    int src_t = t + k - 1; /* padding=1 */
                    if (src_t >= 0 && src_t < num_frames) {
                        sum_val += enc->proj_weight[(oc * HIDDEN_DIM + ic) * CONV_K + k] 
                                   * mixed[src_t * HIDDEN_DIM + ic];
                    }
                }
            }
            /* Store transposed: out[t * OUT_DIM + oc] */
            out[t * OUT_DIM + oc] = sum_val;
        }
    }
    
    /* Step 3: Nearest-neighbor interpolation to latent_length */
    if (latent_length != num_frames) {
        float *temp = (float*)malloc(latent_length * OUT_DIM * sizeof(float));
        for (int t = 0; t < latent_length; t++) {
            int src_t = (int)((float)t / latent_length * num_frames);
            if (src_t >= num_frames) src_t = num_frames - 1;
            memcpy(temp + t * OUT_DIM, out + src_t * OUT_DIM, OUT_DIM * sizeof(float));
        }
        memcpy(out, temp, latent_length * OUT_DIM * sizeof(float));
        free(temp);
    }
    
    free(mixed);
}

int wubumm_cond_enc_latent_length(int num_frames) {
    int latent_length = (int)(num_frames * 44100.0 / 24000.0 * 960.0 / 512.0);
    if (latent_length < 1) latent_length = 1;
    return latent_length;
}
