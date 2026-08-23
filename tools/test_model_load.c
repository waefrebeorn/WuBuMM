/* test_model_real.c — Load REAL Music3 Qwen3-8B LLM weights and run forward pass. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "wubumm_model.h"

extern wubumm_model_t *wubumm_model_load(const char *weight_dir, int max_ctx);

int main(int argc, char **argv) {
    const char *weight_dir = argc > 1 ? argv[1] : "E:/WuBuMM/build/llm_weights";
    int max_ctx = 64;
    
    printf("=== Music3 Qwen3-8B LLM — REAL WEIGHTS ===\n");
    printf("Loading from: %s\n", weight_dir);
    
    clock_t t0 = clock();
    wubumm_model_t *m = wubumm_model_load(weight_dir, max_ctx);
    clock_t t1 = clock();
    
    if (!m) { printf("FAIL: load\n"); return 1; }
    printf("Loaded in %.1f s\n", (double)(t1 - t0) / CLOCKS_PER_SEC);
    
    /* Run forward pass on a single token */
    float x[4096] = {0};
    srand(42);
    for (int i = 0; i < 4096; i++) x[i] = (float)(rand() % 2000 - 1000) / 10000.0f;
    
    printf("Running forward pass (pos=0)...\n");
    clock_t t2 = clock();
    wubumm_model_forward(m, x, 0);
    clock_t t3 = clock();
    
    printf("Forward pass in %.1f s\n", (double)(t3 - t2) / CLOCKS_PER_SEC);
    
    /* Check output */
    int finite = 1, nz = 0;
    double rms = 0;
    for (int i = 0; i < 4096; i++) {
        if (!isfinite(x[i])) finite = 0;
        if (x[i] != 0) nz++;
        rms += (double)x[i] * (double)x[i];
    }
    rms = sqrt(rms / 4096);
    
    printf("Output: finite=%d nonzero=%d rms=%.6f\n", finite, nz, rms);
    printf("First 8: ");
    for (int i = 0; i < 8; i++) printf("%.6f ", x[i]);
    printf("\n");
    
    int pass = finite && nz > 0 && rms > 0;
    printf("\n=== %s ===\n", pass ? "ALL PASSED" : "FAILED");
    
    wubumm_model_close(m);
    return pass ? 0 : 1;
}
