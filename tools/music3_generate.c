/*
 * music3_generate.c — Full Music3 autoregressive generation in C.
 *
 * Pipeline:
 * 1. Load tokens (from Python tokenizer)
 * 2. Prefill LLM (process prompt tokens)
 * 3. Autoregressive loop: sample semantic code → embed → forward → repeat
 * 4. Collect hidden states per frame
 * 5. Save hidden states for depth decoder + condition encoder
 *
 * This replaces the Python LLM inference with pure C code.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "wubumm_model.h"

/* External functions */
extern wubumm_model_t *wubumm_model_load(const char *weight_dir, int max_ctx);

/* Music3 constants */
#define AUDIO_CODE_OFFSET 151675
#define SEMANTIC_VOCAB_SIZE 16384
#define AUDIO_END_TOKEN_ID 151670
#define MAX_FRAMES 2600  /* ~30 seconds */
#define MAX_TOKENS 5000

/* Simple top-k sampling */
static int sample_top_k(const float *logits, int vocab_size, int k, unsigned *seed) {
    /* Find top-k threshold using partial selection */
    float top_vals[51];
    int top_ids[51];
    for (int i = 0; i < k; i++) { top_vals[i] = -1e9f; top_ids[i] = -1; }
    
    for (int i = 0; i < vocab_size; i++) {
        if (logits[i] > top_vals[k-1]) {
            /* Insert into sorted position */
            int pos = k - 1;
            while (pos > 0 && logits[i] > top_vals[pos-1]) {
                top_vals[pos] = top_vals[pos-1];
                top_ids[pos] = top_ids[pos-1];
                pos--;
            }
            top_vals[pos] = logits[i];
            top_ids[pos] = i;
        }
    }
    
    float threshold = top_vals[k - 1];
    
    /* Mask and softmax (only semantic codes + end token) */
    float probs[200];
    int valid_ids[200];
    int n_valid = 0;
    float max_logit = -1e9f;
    
    for (int i = 0; i < SEMANTIC_VOCAB_SIZE; i++) {
        int tid = AUDIO_CODE_OFFSET + i;
        if (tid < vocab_size && logits[tid] >= threshold && n_valid < 200) {
            valid_ids[n_valid] = tid;
            if (logits[tid] > max_logit) max_logit = logits[tid];
            n_valid++;
        }
    }
    /* End token */
    if (AUDIO_END_TOKEN_ID < vocab_size) {
        valid_ids[n_valid] = AUDIO_END_TOKEN_ID;
        if (logits[AUDIO_END_TOKEN_ID] > max_logit) max_logit = logits[AUDIO_END_TOKEN_ID];
        n_valid++;
    }
    
    /* Softmax */
    float sum = 0;
    for (int i = 0; i < n_valid; i++) {
        probs[i] = expf(logits[valid_ids[i]] - max_logit);
        sum += probs[i];
    }
    if (sum < 1e-10f) sum = 1e-10f;
    for (int i = 0; i < n_valid; i++) probs[i] /= sum;
    
    /* Sample */
    float r = (float)(seed[0] = seed[0] * 1103515245u + 12345u) / 4294967296.0f;
    float cum = 0;
    for (int i = 0; i < n_valid; i++) {
        cum += probs[i];
        if (r <= cum) return valid_ids[i];
    }
    return valid_ids[n_valid - 1];
}

int main(int argc, char **argv) {
    const char *token_file = argc > 1 ? argv[1] : "E:/WuBuMM/build/music3_tokens.bin";
    const char *llm_dir = argc > 2 ? argv[2] : "E:/WuBuMM/build/llm_weights";
    const char *output_path = argc > 3 ? argv[3] : "E:/WuBuMM/build/music3_hidden_states.bin";
    int max_frames = argc > 4 ? atoi(argv[4]) : 100;
    /* This used to be `if (max_frames > MAX_FRAMES) max_frames = MAX_FRAMES;` -- a SILENT clamp. A
     * song longer than the ceiling rendered a truncated clip and said nothing, which is the worst
     * outcome for "all media must make": the file exists, so it looks like success.
     *
     * Correction to an earlier note here: it claimed the frame buffers in this tool are sized from
     * MAX_FRAMES. They are not -- no array in this program (or anywhere in the repo) is sized by
     * MAX_FRAMES. The model is loaded for exactly n_tokens + max_frames + 64, i.e. sized from the
     * request. So this ceiling is a deliberate POLICY limit on render length, not a buffer bound,
     * and it is named as such below. The real capacity limit is the model's context, which the
     * loader enforces when it allocates that sequence. */
    if (max_frames > MAX_FRAMES) {
        fprintf(stderr,
                "music3_generate: %d frames requested; this build's policy ceiling is %d frames "
                "(~30 s). Refusing to render a truncated clip. Raise the ceiling deliberately if you "
                "truly need a longer render -- it is a policy limit, not a buffer bound.\n",
                max_frames, MAX_FRAMES);
        return 2;
    }
    
    printf("=== Music3 Autoregressive Generation (C) ===\n");
    printf("Tokens: %s\n", token_file);
    printf("LLM: %s\n", llm_dir);
    printf("Output: %s\n", output_path);
    printf("Max frames: %d\n\n", max_frames);
    
    /* Load tokens */
    printf("[1] Loading tokens...\n");
    FILE *tf = fopen(token_file, "rb");
    if (!tf) { printf("FAIL: open tokens\n"); return 1; }
    fseek(tf, 0, SEEK_END);
    long token_bytes = ftell(tf);
    fseek(tf, 0, SEEK_SET);
    int n_tokens = token_bytes / sizeof(int);
    int *tokens = (int*)malloc(token_bytes);
    fread(tokens, sizeof(int), n_tokens, tf);
    fclose(tf);
    printf("    Loaded %d tokens\n", n_tokens);
    
    /* Load LLM */
    printf("[2] Loading LLM (8B BF16)...\n");
    clock_t t0 = clock();
    wubumm_model_t *llm = wubumm_model_load(llm_dir, n_tokens + max_frames + 64);
    clock_t t1 = clock();
    if (!llm) { printf("FAIL: LLM load\n"); return 1; }
    printf("    Loaded in %.1f s\n", (double)(t1-t0)/CLOCKS_PER_SEC);
    
    /* Prefill: process all prompt tokens */
    printf("[3] Prefill (%d tokens)...\n", n_tokens);
    float *x = (float*)malloc(4096 * sizeof(float));
    
    clock_t t2 = clock();
    for (int pos = 0; pos < n_tokens; pos++) {
        wubumm_model_embed(llm, x, tokens[pos]);
        wubumm_model_forward(llm, x, pos);
        if (pos % 20 == 0) {
            printf("    Token %d/%d\r", pos, n_tokens);
            fflush(stdout);
        }
    }
    clock_t t3 = clock();
    printf("\n    Prefill: %.1f s (%.2f s/token)\n",
           (double)(t3-t2)/CLOCKS_PER_SEC, (double)(t3-t2)/CLOCKS_PER_SEC/n_tokens);
    
    /* Get hidden state after prefill */
    /* The model doesn't expose hidden state directly, so we use the output */
    /* For now, we'll save the final x as the "hidden state" */
    float *prefill_hidden = (float*)malloc(4096 * sizeof(float));
    memcpy(prefill_hidden, x, 4096 * sizeof(float));
    
    /* Save prefill hidden */
    FILE *hf = fopen(output_path, "wb");
    /* Header: n_frames, hidden_dim */
    int header[2] = {0, 4096};
    fwrite(header, sizeof(int), 2, hf);
    
    /* Write prefill hidden as frame 0 */
    fwrite(prefill_hidden, sizeof(float), 4096, hf);
    header[0] = 1;
    
    /* Autoregressive generation */
    printf("[4] Autoregressive generation (%d frames)...\n", max_frames);
    
    /* Get logits from model */
    float *logits = wubumm_model_logits(llm, x);
    if (!logits) { printf("FAIL: logits\n"); return 1; }
    
    unsigned seed = 42;
    int n_generated = 0;
    
    clock_t t4 = clock();
    for (int frame = 0; frame < max_frames; frame++) {
        /* Get fresh logits */
        logits = wubumm_model_logits(llm, x);
        
        /* Sample semantic code */
        int sampled_id = sample_top_k(logits, 200000, 50, &seed);
        
        if (sampled_id == AUDIO_END_TOKEN_ID) {
            printf("    Frame %d: END token\n", frame);
            break;
        }
        
        int semantic_code = sampled_id - AUDIO_CODE_OFFSET;
        
        /* Embed sampled code and feed back */
        wubumm_model_embed(llm, x, semantic_code + AUDIO_CODE_OFFSET);
        wubumm_model_forward(llm, x, n_tokens + frame);
        
        /* Save hidden state */
        fwrite(x, sizeof(float), 4096, hf);
        n_generated++;
        
        if (frame % 10 == 0) {
            clock_t now = clock();
            double elapsed = (double)(now - t4) / CLOCKS_PER_SEC;
            printf("    Frame %d/%d (%.1f s, %.2f s/frame)\n",
                   frame, max_frames, elapsed, elapsed / (frame + 1));
            fflush(stdout);
        }
    }
    clock_t t5 = clock();
    
    /* Update header */
    fseek(hf, 0, SEEK_SET);
    header[0] = n_generated + 1; /* +1 for prefill */
    fwrite(header, sizeof(int), 2, hf);
    fclose(hf);
    
    printf("\n    Generated %d frames in %.1f s (%.2f s/frame)\n",
           n_generated, (double)(t5-t4)/CLOCKS_PER_SEC, (double)(t5-t4)/CLOCKS_PER_SEC/n_generated);
    printf("    Saved to %s\n", output_path);
    
    free(x);
    free(tokens);
    free(prefill_hidden);
    wubumm_model_close(llm);
    return 0;
}
