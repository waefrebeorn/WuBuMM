/*
 * debug_llm.c — Debug LLM autoregressive generation.
 * Check what tokens the model wants to generate.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "wubumm_model.h"

extern wubumm_model_t *wubumm_model_load(const char *weight_dir, int max_ctx);

int main(int argc, char **argv) {
    const char *llm_dir = argc > 1 ? argv[1] : "E:/WuBuMM/build/llm_weights";
    const char *token_file = argc > 2 ? argv[2] : "E:/WuBuMM/build/music3_tokens.bin";
    
    /* Load tokens */
    FILE *tf = fopen(token_file, "rb");
    fseek(tf, 0, SEEK_END);
    int n_tokens = ftell(tf) / sizeof(int);
    fseek(tf, 0, SEEK_SET);
    int *tokens = (int*)malloc(n_tokens * sizeof(int));
    fread(tokens, sizeof(int), n_tokens, tf);
    fclose(tf);
    printf("Loaded %d tokens\n", n_tokens);
    printf("First 10: ");
    for (int i = 0; i < 10 && i < n_tokens; i++) printf("%d ", tokens[i]);
    printf("\n");
    printf("Last 5: ");
    for (int i = n_tokens - 5; i < n_tokens; i++) printf("%d ", tokens[i]);
    printf("\n");
    
    /* Load LLM */
    printf("Loading LLM...\n");
    wubumm_model_t *llm = wubumm_model_load(llm_dir, n_tokens + 100);
    if (!llm) { printf("FAIL\n"); return 1; }
    printf("LLM loaded\n");
    
    /* Prefill */
    float *x = (float*)malloc(4096 * sizeof(float));
    for (int pos = 0; pos < n_tokens; pos++) {
        wubumm_model_embed(llm, x, tokens[pos]);
        wubumm_model_forward(llm, x, pos);
    }
    printf("Prefill done\n");
    
    /* Get logits */
    float *logits = wubumm_model_logits(llm, x);
    
    /* Find top-10 tokens */
    printf("\nTop-10 logits after prefill:\n");
    int top_ids[10] = {0};
    float top_vals[10] = {0};
    for (int i = 0; i < 10; i++) { top_vals[i] = -1e9f; top_ids[i] = -1; }
    
    for (int i = 0; i < 200000; i++) {
        if (logits[i] > top_vals[9]) {
            int pos = 9;
            while (pos > 0 && logits[i] > top_vals[pos-1]) {
                top_vals[pos] = top_vals[pos-1];
                top_ids[pos] = top_ids[pos-1];
                pos--;
            }
            top_vals[pos] = logits[i];
            top_ids[pos] = i;
        }
    }
    
    for (int i = 0; i < 10; i++) {
        int is_audio = (top_ids[i] >= 151675 && top_ids[i] < 151675 + 16384);
        int is_end = (top_ids[i] == 151670);
        printf("  #%d: token=%d logit=%.4f %s %s\n", i+1, top_ids[i], top_vals[i],
               is_audio ? "(AUDIO CODE)" : "", is_end ? "(END)" : "");
    }
    
    /* Check specific token ranges */
    printf("\nLogit at END token (151670): %.4f\n", logits[151670]);
    printf("Logit at first audio code (151675): %.4f\n", logits[151675]);
    printf("Logit at CFG token (151654): %.4f\n", logits[151654]);
    printf("Max audio code logit: ");
    float max_audio = -1e9f;
    int max_audio_id = -1;
    for (int i = 0; i < 16384; i++) {
        if (logits[151675 + i] > max_audio) {
            max_audio = logits[151675 + i];
            max_audio_id = 151675 + i;
        }
    }
    printf("token=%d logit=%.4f\n", max_audio_id, max_audio);
    
    free(x);
    free(tokens);
    wubumm_model_close(llm);
    return 0;
}
