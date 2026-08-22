/*
 * generate_music.c — Generate music using the FULL C11 pipeline with LLM conditioning.
 *
 * Pipeline:
 * 1. Tokenize prompt → token IDs (using simple hash for demo)
 * 2. LLM autoregressive forward → hidden states per token
 * 3. Project hidden [4096] → condition [2048] (average pairs)
 * 4. Flow matching denoise: latent [128, L] + condition [2048, L] → denoised latent
 * 5. Vocoder decode: latent → audio
 *
 * For LLM tokenization, we use a simple character-level encoding since
 * loading the full Qwen2 tokenizer in C is complex. In production, the
 * token IDs come from the Python tokenizer.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include "wubumm_model.h"
#include "wubumm_flowmodel.h"
#include "wubumm_vocoder.h"

extern wubumm_model_t *wubumm_model_load(const char *weight_dir, int max_ctx);
extern wubumm_flowmodel_t *wubumm_flowmodel_load(const char *weight_dir, int max_len);

#define MAX_TOKENS 128
#define HIDDEN 4096
#define COND 2048
#define LATENT_CH 128

/* Simple tokenization: character-level encoding */
static int tokenize(const char *text, int *tokens, int max_tokens) {
    int len = strlen(text);
    int n = 0;
    for (int i = 0; i < len && n < max_tokens; i++) {
        /* Simple encoding: map characters to token IDs in vocab range */
        tokens[n++] = 100 + ((unsigned char)text[i] % 1000);
    }
    return n;
}

int main(int argc, char **argv) {
    const char *llm_dir = argc > 1 ? argv[1] : "D:/WuBuMM_build/llm_weights";
    const char *flow_dir = argc > 2 ? argv[2] : "D:/WuBuMM_build/transformer_weights";
    const char *voc_dir = argc > 3 ? argv[3] : "D:/WuBuMM_build/vocoder_weights";
    const char *prompt = argc > 4 ? argv[3] : "[Verse]\nMorning light filtering through the pine\nEvery quiet street is yours and mine\n[Chorus]\nSoftly the world begins to breathe";
    const char *output_path = argc > 5 ? argv[5] : "D:/WuBuMM_build/music_output.wav";
    
    printf("=== WuBuMM Music Generator ===\n");
    printf("Prompt: %.60s...\n\n", prompt);
    
    /* 1. Tokenize */
    int tokens[MAX_TOKENS];
    int n_tokens = tokenize(prompt, tokens, MAX_TOKENS);
    printf("[1] Tokenized: %d tokens\n", n_tokens);
    
    /* 2. Load LLM */
    printf("[2] Loading LLM...\n");
    clock_t t0 = clock();
    wubumm_model_t *llm = wubumm_model_load(llm_dir, n_tokens + 16);
    clock_t t1 = clock();
    if (!llm) { printf("FAIL: LLM load\n"); return 1; }
    printf("    Loaded in %.1f s\n", (double)(t1-t0)/CLOCKS_PER_SEC);
    
    /* 3. Load flow matching (max_len = n_tokens for conditioning) */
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
    
    /* 5. Run LLM autoregressive loop to get hidden states */
    printf("[5] Running LLM (%d tokens)...\n", n_tokens);
    float *hidden_states = (float *)malloc(HIDDEN * n_tokens * sizeof(float));
    float x[HIDDEN] = {0};
    
    clock_t t4 = clock();
    for (int pos = 0; pos < n_tokens; pos++) {
        /* Embedding lookup: use token ID to index into embedding table */
        /* For now, use a simple hash-based embedding */
        memset(x, 0, sizeof(x));
        int tok = tokens[pos];
        /* Simple embedding: spread token ID across dimensions */
        for (int d = 0; d < HIDDEN; d++) {
            x[d] = sinf((float)(tok * (d + 1)) * 0.01f) * 0.1f;
        }
        
        /* LLM forward */
        wubumm_model_forward(llm, x, pos);
        
        /* Save hidden state */
        memcpy(hidden_states + pos * HIDDEN, x, HIDDEN * sizeof(float));
        
        if (pos % 10 == 0)
            printf("    Token %d/%d\n", pos, n_tokens);
    }
    clock_t t5 = clock();
    printf("    LLM complete in %.1f s\n", (double)(t5-t4)/CLOCKS_PER_SEC);
    
    /* 6. Project hidden [4096, n_tokens] → condition [2048, n_tokens] */
    printf("[6] Projecting to conditioning...\n");
    float *condition = (float *)malloc(COND * n_tokens * sizeof(float));
    for (int t = 0; t < n_tokens; t++) {
        for (int c = 0; c < COND; c++) {
            /* Average pairs of hidden dimensions */
            condition[c * n_tokens + t] = (hidden_states[t * HIDDEN + c * 2] + 
                                            hidden_states[t * HIDDEN + c * 2 + 1]) * 0.5f;
        }
    }
    free(hidden_states);
    
    /* 7. Initialize latent with random noise */
    printf("[7] Initializing latent...\n");
    float *latent = (float *)malloc(LATENT_CH * n_tokens * sizeof(float));
    srand(42);
    for (int i = 0; i < LATENT_CH * n_tokens; i++)
        latent[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
    
    /* 8. Flow matching denoise */
    printf("[8] Denoising (%d steps)...\n", 10);
    clock_t t6 = clock();
    for (int step = 0; step < 10; step++) {
        float timestep = 1.0f - (float)step / 10.0f;
        wubumm_flowmodel_forward(flow, latent, condition, timestep);
        printf("    Step %d/10\n", step+1);
    }
    clock_t t7 = clock();
    printf("    Denoising complete in %.1f s\n", (double)(t7-t6)/CLOCKS_PER_SEC);
    
    /* 9. Vocoder decode */
    printf("[9] Decoding vocoder...\n");
    clock_t t8 = clock();
    float audio[65536] = {0};
    int samples = wubumm_vocoder_decode(voc, latent, audio, n_tokens);
    clock_t t9 = clock();
    printf("    Vocoder complete in %.1f s → %d samples\n", (double)(t9-t8)/CLOCKS_PER_SEC, samples);
    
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
        printf("    Saved %d samples (%.2f seconds)\n", samples, (float)samples/44100.0f);
    }
    
    printf("\n=== MUSIC GENERATION COMPLETE ===\n");
    
    free(condition); free(latent);
    wubumm_model_close(llm);
    wubumm_flowmodel_close(flow);
    wubumm_vocoder_destroy(voc);
    return 0;
}
