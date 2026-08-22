/*
 * wubumm_condition.c — WuBuMM engine: Condition Encoder (hidden state projection).
 *
 * Projects LLM hidden states [4096, L] → flow matching condition [2048, L].
 * Architecture: 1D convolution with kernel size 3, plus layer scaling.
 *
 * Weights from condition_encoder/diffusion_pytorch_model.safetensors:
 *   proj.weight: [2048, 4096, 3]
 *   proj.bias: [2048]
 *   layer_scale: [1]
 *   layer_weight_logits: [8]
 */
#include "wubumm_condition.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define HIDDEN_DIM 4096
#define COND_DIM 2048
#define KERNEL_SIZE 3

struct wubumm_condition {
    const float *proj_w;   /* [COND_DIM, HIDDEN_DIM, KERNEL_SIZE] */
    const float *proj_b;   /* [COND_DIM] */
    float layer_scale;
};

wubumm_condition_t *wubumm_condition_create(const float *proj_w, const float *proj_b, float scale) {
    wubumm_condition_t *c = (wubumm_condition_t *)calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->proj_w = proj_w;
    c->proj_b = proj_b;
    c->layer_scale = scale;
    return c;
}

void wubumm_condition_free(wubumm_condition_t *c) {
    free(c);
}

void wubumm_condition_forward(wubumm_condition_t *c, const float *hidden, float *cond, int n_frames) {
    if (!c || !hidden || !cond) return;
    
    int pad = KERNEL_SIZE / 2; /* = 1 */
    
    for (int t = 0; t < n_frames; t++) {
        for (int oc = 0; oc < COND_DIM; oc++) {
            double sum = c->proj_b[oc];
            for (int ki = 0; ki < KERNEL_SIZE; ki++) {
                int xt = t + ki - pad;
                if (xt < 0) xt = 0;
                if (xt >= n_frames) xt = n_frames - 1;
                for (int ic = 0; ic < HIDDEN_DIM; ic++) {
                    sum += (double)c->proj_w[(oc * HIDDEN_DIM + ic) * KERNEL_SIZE + ki] 
                         * (double)hidden[ic * n_frames + xt];
                }
            }
            cond[oc * n_frames + t] = (float)(sum * c->layer_scale);
        }
    }
}
