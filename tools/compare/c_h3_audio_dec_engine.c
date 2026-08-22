/* tools/compare/c_h3_audio_dec_engine.c — WuBuMM H3 audio decoder engine wrapper.
 * Loads weights from .bin files, builds decoder struct, runs forward, dumps output.
 */
#include "wubumm_h3_audio_dec.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LATENT_C 32
#define HIDDEN 2048
#define CONV_PRE_C 1024
#define POST_C 8
#define OUT_C 1
#define NUM_STAGES 7

static const int decoder_rates[NUM_STAGES] = {5,5,2,2,2,2,2};
static const int decoder_kernels[NUM_STAGES] = {9,9,4,4,4,4,4};

static float *load_bin(const char *path, int count) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); return NULL; }
    float *buf = (float*)malloc((size_t)count * sizeof(float));
    size_t n = fread(buf, sizeof(float), count, f);
    fclose(f);
    if (n != count) { fprintf(stderr, "SHORT: %s got %zu/%d\n", path, n, count); }
    return buf;
}

int main() {
    printf("=== H3 Audio Decoder Engine ===\n");
    
    int T = 16;
    float *latent = load_bin("build/latent.bin", T * LATENT_C);
    if (!latent) return 1;
    
    /* Load all weights */
    printf("Loading weights...\n");
    
    float *dec_in_w = load_bin("build/dec_in_proj.bin", HIDDEN * LATENT_C);
    float *dec_in_b = load_bin("build/dec_in_bias.bin", HIDDEN);
    float *conv_pre_w = load_bin("build/conv_pre_w.bin", CONV_PRE_C * HIDDEN * 7);
    float *conv_pre_b = load_bin("build/conv_pre_b.bin", CONV_PRE_C);
    float *conv_post_w = load_bin("build/conv_post_w.bin", OUT_C * POST_C * 7);
    float *conv_post_b = load_bin("build/conv_post_b.bin", OUT_C);
    
    if (!dec_in_w || !dec_in_b || !conv_pre_w || !conv_pre_b || !conv_post_w || !conv_post_b) {
        fprintf(stderr, "Failed to load core weights\n");
        return 1;
    }
    
    /* Load AMP block weights for each stage */
    float ***c1_w = (float***)malloc(NUM_STAGES * sizeof(float**));
    float ***c1_b = (float***)malloc(NUM_STAGES * sizeof(float**));
    float ***c1_wg = (float***)malloc(NUM_STAGES * sizeof(float**));
    float ***c2_w = (float***)malloc(NUM_STAGES * sizeof(float**));
    float ***c2_b = (float***)malloc(NUM_STAGES * sizeof(float**));
    float ***c2_wg = (float***)malloc(NUM_STAGES * sizeof(float**));
    float ***act_alpha = (float***)malloc(NUM_STAGES * sizeof(float**));
    float ***act_beta = (float***)malloc(NUM_STAGES * sizeof(float**));
    
    for (int s = 0; s < NUM_STAGES; s++) {
        c1_w[s] = (float**)malloc(3 * sizeof(float*));
        c1_b[s] = (float**)malloc(3 * sizeof(float*));
        c1_wg[s] = (float**)malloc(3 * sizeof(float*));
        c2_w[s] = (float**)malloc(3 * sizeof(float*));
        c2_b[s] = (float**)malloc(3 * sizeof(float*));
        c2_wg[s] = (float**)malloc(3 * sizeof(float*));
        act_alpha[s] = (float**)malloc(6 * sizeof(float*));
        act_beta[s] = (float**)malloc(6 * sizeof(float*));
        
        for (int k = 0; k < 3; k++) {
            char name[64];
            sprintf(name, "build/amp_%d_%d_c1_w.bin", s, k);
            c1_w[s][k] = load_bin(name, HIDDEN >> (s+1));
            sprintf(name, "build/amp_%d_%d_c1_b.bin", s, k);
            c1_b[s][k] = load_bin(name, HIDDEN >> (s+1));
            sprintf(name, "build/amp_%d_%d_c1_wg.bin", s, k);
            c1_wg[s][k] = load_bin(name, (HIDDEN >> (s+1)) * 3);
            sprintf(name, "build/amp_%d_%d_c2_w.bin", s, k);
            c2_w[s][k] = load_bin(name, HIDDEN >> (s+1));
            sprintf(name, "build/amp_%d_%d_c2_b.bin", s, k);
            c2_b[s][k] = load_bin(name, HIDDEN >> (s+1));
            sprintf(name, "build/amp_%d_%d_c2_wg.bin", s, k);
            c2_wg[s][k] = load_bin(name, HIDDEN >> (s+1));
            sprintf(name, "build/amp_%d_%d_act_a.bin", s, k);
            act_alpha[s][k*2] = load_bin(name, HIDDEN >> (s+1));
            sprintf(name, "build/amp_%d_%d_act_b.bin", s, k);
            act_beta[s][k*2] = load_bin(name, HIDDEN >> (s+1));
            sprintf(name, "build/amp_%d_%d_act_a2.bin", s, k);
            act_alpha[s][k*2+1] = load_bin(name, HIDDEN >> (s+1));
            sprintf(name, "build/amp_%d_%d_act_b2.bin", s, k);
            act_beta[s][k*2+1] = load_bin(name, HIDDEN >> (s+1));
        }
    }
    
    printf("All weights loaded\n");
    
    /* Build decoder struct */
    h3_audio_decoder_t decoder;
    decoder.dec_in_w = dec_in_w;
    decoder.dec_in_b = dec_in_b;
    decoder.conv_pre_w = conv_pre_w;
    decoder.conv_pre_b = conv_pre_b;
    decoder.conv_post_w = conv_post_w;
    
    /* Set up stages */
    for (int s = 0; s < NUM_STAGES; s++) {
        decoder.stages[s].rate = decoder_rates[s];
        decoder.stages[s].kernel = decoder_kernels[s];
        decoder.stages[s].channels = HIDDEN >> (s+1);
        
        for (int k = 0; k < 3; k++) {
            /* Copy pointers using memcpy since arrays can't be assigned */
            memcpy(&decoder.stages[s].blocks[k].c1_w[0], &c1_w[s][k], sizeof(c1_w[s][k]));
            memcpy(&decoder.stages[s].blocks[k].c1_b[0], &c1_b[s][k], sizeof(c1_b[s][k]));
            memcpy(&decoder.stages[s].blocks[k].c1_wg[0], &c1_wg[s][k], sizeof(c1_wg[s][k]));
            memcpy(&decoder.stages[s].blocks[k].c2_w[0], &c2_w[s][k], sizeof(c2_w[s][k]));
            memcpy(&decoder.stages[s].blocks[k].c2_b[0], &c2_b[s][k], sizeof(c2_b[s][k]));
            memcpy(&decoder.stages[s].blocks[k].c2_wg[0], &c2_wg[s][k], sizeof(c2_wg[s][k]));
            memcpy(&decoder.stages[s].blocks[k].act_alpha[0], &act_alpha[s][k*2], sizeof(act_alpha[s][k*2]));
            memcpy(&decoder.stages[s].blocks[k].act_beta[0], &act_beta[s][k*2], sizeof(act_beta[s][k*2]));
            decoder.stages[s].blocks[k].kernels[0] = 3;
            decoder.stages[s].blocks[k].kernels[1] = 7;
            decoder.stages[s].blocks[k].kernels[2] = 11;
            decoder.stages[s].blocks[k].dilations[0] = 1;
            decoder.stages[s].blocks[k].dilations[1] = 3;
            decoder.stages[s].blocks[k].dilations[2] = 5;
            decoder.stages[s].blocks[k].channels = decoder.stages[s].channels;
        }
    }
    
    /* activation_post */
    decoder.post_alpha = load_bin("build/post_alpha.bin", POST_C);
    decoder.post_beta = load_bin("build/post_beta.bin", POST_C);
    decoder.post_up_filt = NULL;
    decoder.post_down_filt = NULL;
    
    /* Allocate output buffer */
    int out_T = T;
    for (int s = 0; s < NUM_STAGES; s++) out_T *= decoder_rates[s];
    float *audio_out = (float*)malloc((size_t)out_T * sizeof(float));
    
    printf("Running decoder... (T_in=%d, T_out=%d)\n", T, out_T);
    
    int out_len = h3_audio_decode(&decoder, latent, audio_out, T);
    if (out_len <= 0) {
        fprintf(stderr, "Decoder failed\n");
        return 1;
    }
    
    printf("Decoder succeeded, output len=%d\n", out_len);
    
    /* Write output */
    FILE *f = fopen("build/audio_out.bin", "wb");
    if (f) {
        fwrite(audio_out, sizeof(float), out_len, f);
        fclose(f);
        printf("Dumped build/audio_out.bin\n");
    }
    
    /* Cleanup */
    free(latent);
    free(dec_in_w); free(dec_in_b);
    free(conv_pre_w); free(conv_pre_b);
    free(conv_post_w); free(conv_post_b);
    free((void*)decoder.post_alpha); free((void*)decoder.post_beta);
    free(audio_out);
    
    for (int s = 0; s < NUM_STAGES; s++) {
        for (int k = 0; k < 3; k++) {
            free(c1_w[s][k]); free(c1_b[s][k]); free(c1_wg[s][k]);
            free(c2_w[s][k]); free(c2_b[s][k]); free(c2_wg[s][k]);
        }
        free(c1_w[s]); free(c1_b[s]); free(c1_wg[s]);
        free(c2_w[s]); free(c2_b[s]); free(c2_wg[s]);
        free(act_alpha[s]); free(act_beta[s]);
    }
    free(c1_w); free(c1_b); free(c1_wg);
    free(c2_w); free(c2_b); free(c2_wg);
    free(act_alpha); free(act_beta);
    
    return 0;
}