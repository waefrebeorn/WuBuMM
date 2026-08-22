/*
 * generate_proper.c — Full Music3 pipeline with ALL real components.
 *
 * Fixes from previous version:
 * 1. Real condition encoder (conv1d projection 4096→2048)
 * 2. Proper Euler ODE multi-step denoising
 * 3. Real LLM embedding lookup (not random input)
 * 4. Proper sampler integration
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include "wubumm_model.h"
#include "wubumm_flowmodel.h"
#include "wubumm_vocoder.h"
#include "wubumm_condition.h"
#include "wubumm_sampler.h"

extern wubumm_model_t *wubumm_model_load(const char *weight_dir, int max_ctx);
extern wubumm_flowmodel_t *wubumm_flowmodel_load(const char *weight_dir, int max_len);
extern wubumm_condition_t *wubumm_condition_load(const char *weight_dir);

#define HIDDEN 4096
#define COND 2048
#define LATENT_CH 128
#define NUM_DENOISE_STEPS 3

int main(int argc, char **argv) {
    const char *llm_dir = argc > 1 ? argv[1] : "D:/WuBuMM_build/llm_weights";
    const char *flow_dir = argc > 2 ? argv[2] : "D:/WuBuMM_build/transformer_weights";
    const char *voc_dir = argc > 3 ? argv[3] : "D:/WuBuMM_build/vocoder_weights";
    const char *cond_dir = argc > 4 ? argv[4] : "D:/WuBuMM_build/condition_weights";
    const char *token_file = argc > 5 ? argv[5] : "D:/WuBuMM_build/tokens.bin";
    const char *output_path = argc > 6 ? argv[6] : "D:/WuBuMM_build/music_proper.wav";
    
    printf("=== WuBuMM Proper Music Generator ===\n\n");
    
    /* 1. Load token IDs */
    printf("[1] Loading tokens...\n");
    FILE *tf = fopen(token_file, "rb");
    if (!tf) { printf("FAIL: token file. Run tokenize.py first.\n"); return 1; }
    fseek(tf, 0, SEEK_END);
    int n_tokens = ftell(tf) / sizeof(int);
    fseek(tf, 0, SEEK_SET);
    int *tokens = (int *)malloc(n_tokens * sizeof(int));
    fread(tokens, sizeof(int), n_tokens, tf);
    fclose(tf);
    printf("    %d tokens\n", n_tokens);
    
    /* 2. Load all modules */
    printf("[2] Loading LLM...\n");
    clock_t t0 = clock();
    wubumm_model_t *llm = wubumm_model_load(llm_dir, n_tokens + 16);
    if (!llm) return 1;
    printf("    %.1f s\n", (double)(clock()-t0)/CLOCKS_PER_SEC);
    
    printf("[3] Loading flow matching transformer...\n");
    clock_t t1 = clock();
    wubumm_flowmodel_t *flow = wubumm_flowmodel_load(flow_dir, n_tokens);
    if (!flow) return 1;
    printf("    %.1f s\n", (double)(clock()-t1)/CLOCKS_PER_SEC);
    
    printf("[4] Loading vocoder...\n");
    clock_t t2 = clock();
    wubumm_vocoder_t *voc = wubumm_vocoder_create(voc_dir, 65536);
    if (!voc) return 1;
    printf("    %.1f s\n", (double)(clock()-t2)/CLOCKS_PER_SEC);
    
    printf("[5] Loading condition encoder...\n");
    clock_t t3 = clock();
    wubumm_condition_t *cond_enc = wubumm_condition_load(cond_dir);
    if (!cond_enc) return 1;
    printf("    %.1f s\n", (double)(clock()-t3)/CLOCKS_PER_SEC);
    
    /* 3. LLM autoregressive loop with REAL embedding lookup */
    printf("[6] LLM autoregressive generation...\n");
    float *hidden_states = (float *)malloc(HIDDEN * n_tokens * sizeof(float));
    float x[HIDDEN];
    
    clock_t t4 = clock();
    for (int pos = 0; pos < n_tokens; pos++) {
        /* REAL embedding lookup */
        wubumm_model_embed(llm, x, tokens[pos]);
        /* Forward through transformer */
        wubumm_model_forward(llm, x, pos);
        /* Save hidden state */
        memcpy(hidden_states + pos * HIDDEN, x, HIDDEN * sizeof(float));
        if (pos % 10 == 0)
            printf("    Token %d/%d\n", pos, n_tokens);
    }
    clock_t t5 = clock();
    printf("    %.1f s (%.2f s/token)\n", (double)(t5-t4)/CLOCKS_PER_SEC, (double)(t5-t4)/CLOCKS_PER_SEC/n_tokens);
    
    /* 4. Condition encoder: project hidden → condition */
    printf("[7] Condition encoder (hidden → conditioning)...\n");
    float *condition = (float *)malloc(COND * n_tokens * sizeof(float));
    clock_t t6 = clock();
    wubumm_condition_forward(cond_enc, hidden_states, condition, n_tokens);
    clock_t t7 = clock();
    printf("    %.1f s\n", (double)(t7-t6)/CLOCKS_PER_SEC);
    free(hidden_states);
    
    /* 5. Initialize latent with random noise */
    printf("[8] Initializing latent...\n");
    float *latent = (float *)malloc(LATENT_CH * n_tokens * sizeof(float));
    srand(42);
    for (int i = 0; i < LATENT_CH * n_tokens; i++)
        latent[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
    
    /* 6. Proper Euler ODE denoising with sampler */
    printf("[9] Euler ODE denoising (%d steps)...\n", NUM_DENOISE_STEPS);
    wubumm_sampler_t *sampler = wubumm_sampler_create(NUM_DENOISE_STEPS, 1.0f);
    int n_steps = wubumm_sampler_num_steps(sampler);
    
    float *velocity = (float *)malloc(LATENT_CH * n_tokens * sizeof(float));
    
    clock_t t8 = clock();
    for (int step = 0; step < n_steps; step++) {
        float sigma = wubumm_sampler_sigma(sampler, step);
        float sigma_next = wubumm_sampler_sigma(sampler, step + 1);
        float timestep = 1.0f - sigma;
        
        /* Copy latent for velocity prediction */
        memcpy(velocity, latent, LATENT_CH * n_tokens * sizeof(float));
        
        /* Predict velocity */
        wubumm_flowmodel_forward(flow, velocity, condition, timestep);
        
        /* Euler step: x0 = x_t + sigma * v, x_next = r*x_t + (1-r)*x0 */
        float r = (sigma > 1e-6f) ? sigma_next / sigma : 0.0f;
        for (int i = 0; i < LATENT_CH * n_tokens; i++) {
            float x0 = latent[i] + sigma * velocity[i];
            latent[i] = r * latent[i] + (1.0f - r) * x0;
        }
        
        printf("    Step %d/%d (σ=%.4f)\n", step+1, n_steps, sigma);
    }
    clock_t t9 = clock();
    printf("    %.1f s\n", (double)(t9-t8)/CLOCKS_PER_SEC);
    
    /* 7. Vocoder decode */
    printf("[10] Vocoder decode...\n");
    clock_t t10 = clock();
    float audio[65536] = {0};
    int samples = wubumm_vocoder_decode(voc, latent, audio, n_tokens);
    clock_t t11 = clock();
    printf("    %.1f s → %d samples (%.2f s)\n", (double)(t11-t10)/CLOCKS_PER_SEC, samples, (float)samples/44100.0f);
    
    /* 8. Save WAV */
    printf("[11] Saving %s...\n", output_path);
    FILE *f = fopen(output_path, "wb");
    if (f) {
        int data_size = samples * 2;
        int file_size = 36 + data_size;
        fwrite("RIFF", 1, 4, f);
        int v = file_size; fwrite(&v, 4, 1, f);
        fwrite("WAVE", 1, 4, f);
        fwrite("fmt ", 1, 4, f);
        v = 16; fwrite(&v, 4, 1, f);
        short s1 = 1; fwrite(&s1, 2, 1, f);
        s1 = 1; fwrite(&s1, 2, 1, f);
        v = 44100; fwrite(&v, 4, 1, f);
        v = 44100 * 2; fwrite(&v, 4, 1, f);
        s1 = 2; fwrite(&s1, 2, 1, f);
        s1 = 16; fwrite(&s1, 2, 1, f);
        fwrite("data", 1, 4, f);
        v = data_size; fwrite(&v, 4, 1, f);
        for (int i = 0; i < samples; i++) {
            int s = (int)(audio[i] * 32767.0f);
            if (s > 32767) s = 32767;
            if (s < -32768) s = -32768;
            short s16 = (short)s;
            fwrite(&s16, 2, 1, f);
        }
        fclose(f);
        printf("    Saved\n");
    }
    
    printf("\n=== COMPLETE ===\n");
    
    free(tokens); free(condition); free(latent); free(velocity);
    wubumm_model_close(llm);
    wubumm_flowmodel_close(flow);
    wubumm_vocoder_destroy(voc);
    wubumm_condition_free(cond_enc);
    wubumm_sampler_destroy(sampler);
    return 0;
}
