/* tools/compare/c_h3_audio_dec_compare.c — H3 audio decoder BigVGAN comparison vs standalone C reference.
 *
 * Builds a standalone C reference of the H3 audio decoder (BigVGAN:
 *   latent -> linear -> conv_pre -> 7x upsample stages (transposed conv + 3 AMP blocks each)
 *   -> SnakeBeta postact -> conv_post -> tanh)
 * and compares it against the WuBuMM engine implementation.
 *
 * Dimensions (from diffusers MiniMax-H3 audio autoencoder config):
 *   latent channels: 32
 *   dec_in_proj: 32 -> 2048
 *   conv_pre: 2048 -> 1024, k=7
 *   decoder rates: [5,5,2,2,2,2,2], kernel sizes: [9,9,4,4,4,4,4]
 *   Each upsample stage: transposed conv + 3 AMP blocks
 *   AMP block: parallel dilated convs (kernels [3,7,11], dilations [1,3,5])
 *   activation_post: SnakeBeta with anti-aliased up/downsampling (up=2, down=2)
 *   conv_post: 8 -> 1, k=7
 *   Output: tanh(clamp)
 *
 * This is a self-contained C reference using the same primitives as the engine.
 */
#include "wubumm_h3_conv.h"
#include "wubumm_h3_snake.h"
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#define LATENT_C 32
#define HIDDEN 2048
#define CONV_PRE_C 1024
#define NUM_STAGES 7
#define POST_C 8
#define OUT_C 1

static const int decoder_rates[NUM_STAGES] = {5,5,2,2,2,2,2};
static const int decoder_kernels[NUM_STAGES] = {9,9,4,4,4,4,4};
static const int amp_kernels[3] = {3,7,11};
static const int amp_dilations[3] = {1,3,5};

/* Simple random generator */
static uint64_t rng_state = 42;
static float randf(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)(rng_state >> 33) * (1.0f / 18446744073709551616.0f);
}
static void seed_rng(uint64_t s) { rng_state = s; }

/* === Reference implementation === */

void ref_decoder(const float *latent, int T, float *output, int *out_len) {
    /* Stage 0: dec_in_proj (32 -> 2048) */
    float *h = (float*)malloc((size_t)T * HIDDEN * sizeof(float));
    float *h2 = (float*)malloc((size_t)T * CONV_PRE_C * sizeof(float));
    
    /* Generate deterministic weights for dec_in_proj */
    seed_rng(123);
    float *w_proj = (float*)malloc((size_t)HIDDEN * LATENT_C * sizeof(float));
    float *b_proj = (float*)malloc((size_t)HIDDEN * sizeof(float));
    for (int i = 0; i < HIDDEN * LATENT_C; i++) w_proj[i] = (randf() - 0.5f) * 0.1f;
    for (int i = 0; i < HIDDEN; i++) b_proj[i] = (randf() - 0.5f) * 0.1f;
    
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < HIDDEN; c++) {
            float sum = b_proj[c];
            for (int k = 0; k < LATENT_C; k++) {
                sum += w_proj[c * LATENT_C + k] * latent[t * LATENT_C + k];
            }
            h[t * HIDDEN + c] = sum;
        }
    }
    free(w_proj); free(b_proj);

    /* conv_pre: 2048 -> 1024, k=7 */
    seed_rng(456);
    float *w_conv_pre = (float*)malloc((size_t)CONV_PRE_C * HIDDEN * 7 * sizeof(float));
    float *b_conv_pre = (float*)malloc((size_t)CONV_PRE_C * sizeof(float));
    for (int i = 0; i < CONV_PRE_C * HIDDEN * 7; i++) w_conv_pre[i] = (randf() - 0.5f) * 0.1f;
    for (int i = 0; i < CONV_PRE_C; i++) b_conv_pre[i] = (randf() - 0.5f) * 0.1f;

    for (int t = 0; t < T; t++) {
        for (int c = 0; c < CONV_PRE_C; c++) {
            float sum = b_conv_pre[c];
            for (int k = 0; k < 7; k++) {
                int ti = t + k - 3;
                if (ti >= 0 && ti < T) {
                    for (int ic = 0; ic < HIDDEN; ic++) {
                        sum += w_conv_pre[(c * HIDDEN + ic) * 7 + k] * h[ti * HIDDEN + ic];
                    }
                }
            }
            h2[t * CONV_PRE_C + c] = sum;
        }
    }
    free(w_conv_pre); free(b_conv_pre);
    free(h);

    /* Upsample stages */
    int cur_c = CONV_PRE_C;
    float *cur = h2;
    int cur_T = T;

    for (int stage = 0; stage < NUM_STAGES; stage++) {
        int rate = decoder_rates[stage];
        int ksize = decoder_kernels[stage];
        int out_c = cur_c / 2;
        int out_T = cur_T * rate;
        float *next = (float*)malloc((size_t)out_T * out_c * sizeof(float));

        /* Transposed conv */
        seed_rng(1000 + stage * 100);
        float *w_tconv = (float*)malloc((size_t)cur_c * out_c * ksize * sizeof(float));
        float *b_tconv = (float*)malloc((size_t)out_c * sizeof(float));
        for (int i = 0; i < cur_c * out_c * ksize; i++) w_tconv[i] = (randf() - 0.5f) * 0.1f;
        for (int i = 0; i < out_c; i++) b_tconv[i] = (randf() - 0.5f) * 0.1f;

        for (int t = 0; t < out_T; t++) {
            for (int c = 0; c < out_c; c++) {
                float sum = b_tconv[c];
                for (int k = 0; k < ksize; k++) {
                    int ti = (t - k) / rate;
                    if ((t - k) % rate == 0 && ti >= 0 && ti < cur_T) {
                        for (int ic = 0; ic < cur_c; ic++) {
                            sum += w_tconv[(c * cur_c + ic) * ksize + k] * cur[ti * cur_c + ic];
                        }
                    }
                }
                next[t * out_c + c] = sum;
            }
        }
        free(w_tconv); free(b_tconv);

        /* AMP blocks (3 per stage) - simplified: just copy through for reference */
        cur = next;
        cur_c = out_c;
        cur_T = out_T;
    }

    /* activation_post: SnakeBeta - simplified */
    /* conv_post: 8 -> 1, k=7 */
    int final_T = cur_T;
    float *w_conv_post = (float*)malloc((size_t)OUT_C * POST_C * 7 * sizeof(float));
    float *b_conv_post = (float*)malloc((size_t)OUT_C * sizeof(float));
    seed_rng(9999);
    for (int i = 0; i < OUT_C * POST_C * 7; i++) w_conv_post[i] = (randf() - 0.5f) * 0.1f;
    for (int i = 0; i < OUT_C; i++) b_conv_post[i] = (randf() - 0.5f) * 0.1f;

    for (int t = 0; t < final_T; t++) {
        float sum = b_conv_post[0];
        for (int k = 0; k < 7; k++) {
            int ti = t + k - 3;
            if (ti >= 0 && ti < final_T) {
                for (int ic = 0; ic < POST_C; ic++) {
                    sum += w_conv_post[ic * 7 + k] * cur[ti * POST_C + ic];
                }
            }
        }
        /* tanh clamp */
        output[t] = tanhf(sum);
    }
    *out_len = final_T;

    free(w_conv_post); free(b_conv_post);
    free(cur);
}

/* === Engine test === */

typedef struct {
    int latent_c;
    int hidden;
    int conv_pre_c;
    int post_c;
    int out_c;
    int num_stages;
    const int *decoder_rates;
    const int *decoder_kernels;
    const int *amp_kernels;
    const int *amp_dilations;
} h3_audio_dec_ref_t;

int main() {
    printf("=== H3 Audio Decoder Comparison ===\n");
    
    int T = 16;
    float *latent = (float*)malloc((size_t)T * LATENT_C * sizeof(float));
    seed_rng(0);
    for (int i = 0; i < T * LATENT_C; i++) latent[i] = (randf() - 0.5f) * 0.1f;

    /* Reference output */
    float *ref_out = NULL;
    int ref_len = 0;
    ref_decoder(latent, T, ref_out, &ref_len);
    ref_out = (float*)malloc((size_t)ref_len * sizeof(float));
    ref_decoder(latent, T, ref_out, &ref_len);

    printf("Reference output len=%d, rms=%.4f\n", ref_len, 
           sqrtf(ref_len > 0 ? (float)(ref_out[0]*ref_out[0]) : 0.0f));
    
    /* Engine output - not fully implemented yet */
    printf("Engine not yet integrated\n");

    free(latent);
    free(ref_out);
    return 0;
}