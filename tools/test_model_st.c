/*
 * test_model_st.c — Test loading Qwen3-8B directly from safetensors.
 *
 * Usage: test_model_st.exe [model_dir]
 *   default: D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "wubumm_model.h"

/* Declare our safetensors loader */
extern wubumm_model_t *wubumm_model_load_st(const char *model_dir, int max_ctx);

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] 
        : "D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model";
    
    fprintf(stderr, "=== WuBuMM C11 Model Load from Safetensors ===\n");
    fprintf(stderr, "Dir: %s\n\n", dir);
    
    wubumm_model_t *m = wubumm_model_load_st(dir, 512);
    if (!m) {
        fprintf(stderr, "FAILED to load model\n");
        return 1;
    }
    
    fprintf(stderr, "\n=== Model loaded successfully ===\n");
    
    /* Test: embed token 100, run one forward */
    float x[4096] = {0};
    wubumm_model_embed(m, x, 100);
    fprintf(stderr, "Embed token 100: x[0]=%f x[1]=%f\n", x[0], x[1]);
    
    wubumm_model_forward(m, x, 0);
    fprintf(stderr, "Forward pos=0: x[0]=%f x[1]=%f\n", x[0], x[1]);
    
    float *logits = wubumm_model_logits(m, x);
    fprintf(stderr, "Logits: logits[0]=%f logits[1]=%f\n", logits[0], logits[1]);
    
    /* Find argmax */
    int argmax = 0;
    for (int i = 1; i < 200000; i++)
        if (logits[i] > logits[argmax]) argmax = i;
    fprintf(stderr, "Argmax token: %d (logit=%f)\n", argmax, logits[argmax]);
    
    wubumm_model_close(m);
    fprintf(stderr, "\n=== DONE ===\n");
    return 0;
}
