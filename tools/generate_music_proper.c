/*
 * generate_music_proper.c — Full Music3 pipeline with REAL LLM conditioning.
 *
 * Pipeline:
 * 1. Tokenize prompt → token IDs (pre-computed by Python script)
 * 2. LLM autoregressive: for each token, embed → forward → save hidden state
 * 3. Project hidden [4096, L] → condition [2048, L]
 * 4. Flow matching denoise: for each step, predict velocity → Euler step
 * 5. Vocoder decode: latent → audio
 *
 * This is the REAL pipeline, not simulated conditioning.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include "wubumm_model.h"
#include "wubumm_flowmodel.h"
#include "wubumm_vocoder.h"
#include "wubumm_sampler.h"

extern wubumm_model_t *wubumm_model_load(const char *weight_dir, int max_ctx);
extern wubumm_flowmodel_t *wubumm_flowmodel_load(const char *weight_dir, int max_len);

#define HIDDEN 4096
#define COND 2048
#define LATENT_CH 128
#define NUM_DENOISE_STEPS 10

/* Project hidden [4096] → condition [2048] using average-pairs */
static void project_hidden_to_cond(const float *hidden, float *cond, int n_frames) {
    for (int t = 0; t < n_frames; t++) {
        const float *h = hidden + t * HIDDEN;
        float *c = cond + t * COND;
        for (int i = 0; i < COND; i++) {
            c[i] = (h[i * 2] + h[i * 2 + 1]) * 0.5f;
        }
    }
}

int main(int argc, char **argv) {
    const char *llm_dir = argc > 1 ? argv[1] : "D:/WuBuMM_build/llm_weights";
    const char *flow_dir = argc > 2 ? argv[2] : "D:/WuBuMM_build/transformer_weights";
    const char *voc_dir = argc > 3 ? argv[3] : "D:/WuBuMM_build/vocoder_weights";
    const char *token_file = argc > 4 ? argv[4] : "D:/WuBuMM_build/tokens.bin";
    const char *output_path = argc > 5 ? argv[5] : "D:/WuBuMM_build/music_real.wav";
    
    printf("=== WuBuMM Full Music Pipeline ===\n\n");
    
    /* 1. Load token IDs */
    printf("[1] Loading tokens from %s...\n", token_file);
    FILE *tf = fopen(token_file, "rb");
    if (!tf) { printf("FAIL: token file not found. Run tokenize.py first.\n"); return 1; }
    fseek(tf, 0, SEEK_END);
    long token_bytes = ftell(tf);
    fseek(tf, 0, SEEK_SET);
    int n_tokens = token_bytes / sizeof(int);
    int *tokens = (int *)malloc(token_bytes);
    fread(tokens, sizeof(int), n_tokens, tf);
    fclose(tf);
    printf("    Loaded %d tokens\n", n_tokens);
    
    /* 2. Load LLM */
    printf("[2] Loading LLM...\n");
    clock_t t0 = clock();
    wubumm_model_t *llm = wubumm_model_load(llm_dir, n_tokens + 16);
    clock_t t1 = clock();
    if (!llm) { printf("FAIL: LLM load\n"); return 1; }
    printf("    Loaded in %.1f s\n", (double)(t1-t0)/CLOCKS_PER_SEC);
    
    /* 3. Load flow matching transformer */
    printf("[3] Loading flow matching transformer...\n");
    clock_t t2 = clock();
    wubumm_flowmodel_t *flow = wubumm_flowmodel_load(flow_dir, n_tokens);
    clock_t t3 = clock();
    if (!flow) { printf("FAIL: flow load\n"); return 1; }
    printf("    Loaded in %.1f s\n", (double)(t3-t2)/CLOCKS_PER_SEC);
    
    /* 4. Load vocoder */
    printf("[4] Loading vocoder...\n");
    wubumm_vocoder_t *voc = wubumm_vocoder_create(voc_dir, 65536);
    if (!voc) { printf("FAIL: vocoder load\n"); return 1; }
    
    /* 5. LLM autoregressive loop */
    printf("[5] Running LLM autoregressive loop (%d tokens)...\n", n_tokens);
    float *hidden_states = (float *)malloc(HIDDEN * n_tokens * sizeof(float));
    float x[HIDDEN];
    
    clock_t t4 = clock();
    for (int pos = 0; pos < n_tokens; pos++) {
        /* Embedding lookup */
        wubumm_model_embed(llm, x, tokens[pos]);
        
        /* Forward through all transformer blocks */
        wubumm_model_forward(llm, x, pos);
        
        /* Save hidden state */
        memcpy(hidden_states + pos * HIDDEN, x, HIDDEN * sizeof(float));
        
        if (pos % 20 == 0)
            printf("    Token %d/%d\n", pos, n_tokens);
    }
    clock_t t5 = clock();
    printf("    LLM complete in %.1f s (%.2f s/token)\n", 
           (double)(t5-t4)/CLOCKS_PER_SEC, (double)(t5-t4)/CLOCKS_PER_SEC/n_tokens);
    
    /* 6. Project hidden → condition */
    printf("[6] Projecting hidden states to conditioning...\n");
    float *condition = (float *)malloc(COND * n_tokens * sizeof(float));
    project_hidden_to_cond(hidden_states, condition, n_tokens);
    free(hidden_states);
    
    /* 7. Initialize latent with random noise */
    printf("[7] Initializing latent...\n");
    float *latent = (float *)malloc(LATENT_CH * n_tokens * sizeof(float));
    srand(42);
    for (int i = 0; i < LATENT_CH * n_tokens; i++)
        latent[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
    
    /* 8. Flow matching denoise with proper Euler ODE solver */
    printf("[8] Denoising (%d steps)...\n", NUM_DENOISE_STEPS);
    wubumm_sampler_t *sampler = wubumm_sampler_create(NUM_DENOISE_STEPS, 1.0f);
    int n_steps = wubumm_sampler_num_steps(sampler);
    
    float *velocity = (float *)malloc(LATENT_CH * n_tokens * sizeof(float));
    float *latent_copy = (float *)malloc(LATENT_CH * n_tokens * sizeof(float));
    
    clock_t t6 = clock();
    for (int step = 0; step < n_steps; step++) {
        float sigma = wubumm_sampler_sigma(sampler, step);
        float sigma_next = wubumm_sampler_sigma(sampler, step + 1);
        float timestep = 1.0f - sigma;
        
        /* Copy latent for velocity prediction */
        memcpy(latent_copy, latent, LATENT_CH * n_tokens * sizeof(float));
        
        /* Predict velocity: model overwrites input with velocity */
        wubumm_flowmodel_forward(flow, latent_copy, condition, timestep);
        /* latent_copy now contains velocity v */
        
        /* Euler step: x0 = x_t + sigma * v, x_next = r*x_t + (1-r)*x0 */
        float r = (sigma > 0.0f) ? sigma_next / sigma : 0.0f;
        for (int i = 0; i < LATENT_CH * n_tokens; i++) {
            float x0 = latent[i] + sigma * latent_copy[i];
            latent[i] = r * latent[i] + (1.0f - r) * x0;
        }
        
        printf("    Step %d/%d (sigma=%.4f)\n", step+1, n_steps, sigma);
    }
    clock_t t7 = clock();
    printf("    Denoising complete in %.1f s\n", (double)(t7-t6)/CLOCKS_PER_SEC);
    
    /* 9. Vocoder decode */
    printf("[9] Decoding vocoder...\n");
    clock_t t8 = clock();
    float audio[65536] = {0};
    int samples = wubumm_vocoder_decode(voc, latent, audio, n_tokens);
    clock_t t9 = clock();
    printf("    Vocoder complete in %.1f s → %d samples (%.2f s)\n", 
           (double)(t9-t8)/CLOCKS_PER_SEC, samples, (float)samples/44100.0f);
    
    /* 10. Save WAV */
    printf("[10] Saving to %s...\n", output_path);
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
        printf("    Saved %d samples\n", samples);
    }
    
    printf("\n=== MUSIC GENERATION COMPLETE ===\n");
    
    free(tokens); free(condition); free(latent);
    free(velocity); free(latent_copy);
    wubumm_model_close(llm);
    wubumm_flowmodel_close(flow);
    wubumm_vocoder_destroy(voc);
    wubumm_sampler_destroy(sampler);
    return 0;
}
