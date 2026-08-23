/*
 * music3_generate_cfg.c — Music3 autoregressive generation with Classifier-Free Guidance.
 *
 * The key insight: Music3 uses CFG during sampling.
 * guided_logits = unconditional + scale * (conditional - unconditional)
 * Without CFG, the model generates text. With CFG, it generates audio codes.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "wubumm_model.h"

/* Music3 constants */
extern wubumm_model_t *wubumm_model_load(const char *weight_dir, int max_ctx);

#define AUDIO_CODE_OFFSET 151675
#define SEMANTIC_VOCAB_SIZE 16384
#define AUDIO_END_TOKEN_ID 151670
#define AUDIO_CFG_TOKEN_ID 151654
#define MAX_FRAMES 2600

/* CFG scale from Music3 code */
#define AR_CFG_SCALE 1.5f
#define AR_CFG_TOP_K 50

/* Simple xorshift RNG */
static unsigned rng_state = 42;
static unsigned xorshift(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

/* Sample with CFG: guided = uncond + scale * (cond - uncond) */
static int sample_cfg(float *cond_logits, float *uncond_logits, int vocab_size,
                       int top_k, float cfg_scale) {
    /* Apply CFG: guided = uncond + scale * (cond - uncond) */
    float guided[200000]; /* Full vocab */
    for (int i = 0; i < vocab_size; i++) {
        guided[i] = uncond_logits[i] + cfg_scale * (cond_logits[i] - uncond_logits[i]);
    }
    
    /* Mask: only allow semantic codes and end token */
    for (int i = 0; i < vocab_size; i++) {
        if (i >= AUDIO_CODE_OFFSET && i < AUDIO_CODE_OFFSET + SEMANTIC_VOCAB_SIZE) continue;
        if (i == AUDIO_END_TOKEN_ID) continue;
        guided[i] = -1e9f;
    }
    
    /* Find top-k threshold */
    float threshold = -1e9f;
    for (int iter = 0; iter < top_k; iter++) {
        float max_val = -1e9f;
        int max_idx = -1;
        for (int i = 0; i < vocab_size; i++) {
            if (guided[i] > max_val) {
                max_val = guided[i];
                max_idx = i;
            }
        }
        if (iter == top_k - 1) threshold = max_val;
        if (max_idx >= 0) guided[max_idx] = -1e9f;
    }
    
    /* Collect valid tokens and softmax */
    float probs[200000];
    float max_logit = -1e9f;
    int n_valid = 0;
    
    for (int i = 0; i < vocab_size; i++) {
        if (guided[i] >= threshold) {
            if (guided[i] > max_logit) max_logit = guided[i];
            n_valid++;
        }
    }
    
    if (n_valid == 0) return AUDIO_END_TOKEN_ID;
    
    float sum = 0;
    for (int i = 0; i < vocab_size; i++) {
        if (guided[i] >= threshold) {
            probs[i] = expf(guided[i] - max_logit);
            sum += probs[i];
        } else {
            probs[i] = 0;
        }
    }
    if (sum < 1e-10f) sum = 1e-10f;
    for (int i = 0; i < vocab_size; i++) probs[i] /= sum;
    
    /* Sample */
    float r = (float)xorshift() / 4294967296.0f;
    float cum = 0;
    for (int i = 0; i < vocab_size; i++) {
        cum += probs[i];
        if (r <= cum) return i;
    }
    return AUDIO_END_TOKEN_ID;
}

int main(int argc, char **argv) {
    const char *llm_dir = argc > 1 ? argv[1] : "E:/WuBuMM/build/llm_weights";
    const char *cond_tokens_file = argc > 2 ? argv[2] : "E:/WuBuMM/build/music3_tokens_cond.bin";
    const char *uncond_tokens_file = argc > 3 ? argv[3] : "E:/WuBuMM/build/music3_tokens_uncond.bin";
    const char *output_path = argc > 4 ? argv[4] : "E:/WuBuMM/build/music3_hidden_states_cfg.bin";
    int max_frames = argc > 5 ? atoi(argv[5]) : 10;
    
    printf("=== Music3 Generation with CFG ===\n");
    
    /* Load conditional tokens */
    FILE *cf = fopen(cond_tokens_file, "rb");
    if (!cf) { printf("FAIL: open cond tokens\n"); return 1; }
    fseek(cf, 0, SEEK_END);
    int n_cond_tokens = ftell(cf) / sizeof(int);
    fseek(cf, 0, SEEK_SET);
    int *cond_tokens = (int*)malloc(n_cond_tokens * sizeof(int));
    fread(cond_tokens, sizeof(int), n_cond_tokens, cf);
    fclose(cf);
    printf("Cond tokens: %d\n", n_cond_tokens);
    
    /* Load unconditional tokens */
    FILE *uf = fopen(uncond_tokens_file, "rb");
    if (!uf) { printf("FAIL: open uncond tokens\n"); return 1; }
    fseek(uf, 0, SEEK_END);
    int n_uncond_tokens = ftell(uf) / sizeof(int);
    fseek(uf, 0, SEEK_SET);
    int *uncond_tokens = (int*)malloc(n_uncond_tokens * sizeof(int));
    fread(uncond_tokens, sizeof(int), n_uncond_tokens, uf);
    fclose(uf);
    printf("Uncond tokens: %d\n", n_uncond_tokens);
    
    /* Load LLM */
    printf("Loading LLM...\n");
    wubumm_model_t *llm = wubumm_model_load(llm_dir, n_cond_tokens + max_frames + 64);
    if (!llm) { printf("FAIL: LLM load\n"); return 1; }
    
    /* Prefill conditional */
    printf("Prefill conditional...\n");
    float *x_cond = (float*)malloc(4096 * sizeof(float));
    for (int pos = 0; pos < n_cond_tokens; pos++) {
        wubumm_model_embed(llm, x_cond, cond_tokens[pos]);
        wubumm_model_forward(llm, x_cond, pos);
    }
    
    /* Prefill unconditional */
    printf("Prefill unconditional...\n");
    float *x_uncond = (float*)malloc(4096 * sizeof(float));
    for (int pos = 0; pos < n_uncond_tokens; pos++) {
        wubumm_model_embed(llm, x_uncond, uncond_tokens[pos]);
        wubumm_model_forward(llm, x_uncond, pos);
    }
    
    /* Get logits */
    float *cond_logits = wubumm_model_logits(llm, x_cond);
    float *uncond_logits = wubumm_model_logits(llm, x_uncond);
    
    /* Sample first token with CFG */
    int sampled = sample_cfg(cond_logits, uncond_logits, 200000, AR_CFG_TOP_K, AR_CFG_SCALE);
    printf("First sampled token: %d", sampled);
    if (sampled == AUDIO_END_TOKEN_ID) printf(" (END)");
    else if (sampled >= AUDIO_CODE_OFFSET && sampled < AUDIO_CODE_OFFSET + SEMANTIC_VOCAB_SIZE)
        printf(" (AUDIO CODE %d)", sampled - AUDIO_CODE_OFFSET);
    printf("\n");
    
    /* Check if it's an audio code */
    if (sampled == AUDIO_END_TOKEN_ID) {
        printf("END token — generation complete\n");
    } else if (sampled >= AUDIO_CODE_OFFSET && sampled < AUDIO_CODE_OFFSET + SEMANTIC_VOCAB_SIZE) {
        printf("SUCCESS: First token is an audio code!\n");
    } else {
        printf("FAIL: First token is text (%d)\n", sampled);
    }
    
    free(x_cond); free(x_uncond);
    free(cond_tokens); free(uncond_tokens);
    wubumm_model_close(llm);
    return 0;
}
