/* test_flowmodel_real.c — Load REAL Music3 transformer weights and run forward pass. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "wubumm_flowmodel.h"

/* Declare loader */
extern wubumm_flowmodel_t *wubumm_flowmodel_load(const char *weight_dir, int max_len);

int main(int argc, char **argv) {
    const char *weight_dir = argc > 1 ? argv[1] : "E:/WuBuMM/build/transformer_weights";
    int max_len = 16; /* match actual input length */
    
    printf("=== Music3 Flow Matching Transformer — REAL WEIGHTS ===\n");
    printf("Loading from: %s\n", weight_dir);
    
    clock_t t0 = clock();
    wubumm_flowmodel_t *m = wubumm_flowmodel_load(weight_dir, max_len);
    clock_t t1 = clock();
    
    if (!m) {
        printf("FAIL: load\n");
        return 1;
    }
    printf("Loaded in %.1f s\n", (double)(t1 - t0) / CLOCKS_PER_SEC);
    
    /* Create test input */
    int IC = 128, COND = 2048, L = 16;
    float *latent = (float *)malloc(IC * L * sizeof(float));
    float *cond = (float *)malloc(COND * L * sizeof(float));
    
    srand(42);
    for (int i = 0; i < IC * L; i++) latent[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
    for (int i = 0; i < COND * L; i++) cond[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
    
    printf("Running forward pass (L=%d, IC=%d, COND=%d)...\n", L, IC, COND);
    
    clock_t t2 = clock();
    wubumm_flowmodel_forward(m, latent, cond, 0.5f);
    clock_t t3 = clock();
    
    printf("Forward pass in %.1f s\n", (double)(t3 - t2) / CLOCKS_PER_SEC);
    
    /* Check output */
    int finite = 1, nz = 0;
    double rms = 0;
    for (int i = 0; i < IC * L; i++) {
        if (!isfinite(latent[i])) finite = 0;
        if (latent[i] != 0) nz++;
        rms += (double)latent[i] * latent[i];
    }
    rms = sqrt(rms / (IC * L));
    
    printf("Output: finite=%d nonzero=%d rms=%.6f\n", finite, nz, rms);
    printf("First 8: ");
    for (int i = 0; i < 8 && i < IC*L; i++) printf("%.6f ", latent[i]);
    printf("\n");
    
    int pass = finite && nz > 0 && rms > 0 && rms < 100;
    printf("\n=== %s ===\n", pass ? "ALL PASSED" : "FAILED");
    
    free(latent); free(cond);
    wubumm_flowmodel_close(m);
    return pass ? 0 : 1;
}
