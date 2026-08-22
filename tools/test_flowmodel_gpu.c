/* test_flowmodel_gpu.c — Differential: GPU forward vs CPU forward on REAL weights.
 * Same random latent+condition, run both paths, compare max abs diff.
 * Reports PASS only if finite AND within BF16 tolerance (1e-2). */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include "wubumm_flowmodel.h"
#include "wubumm_gpu.h"

extern wubumm_flowmodel_t *wubumm_flowmodel_load(const char *weight_dir, int max_len);

int main(int argc, char **argv) {
    const char *flow_dir = argc > 1 ? argv[1] : "D:/WuBuMM_build/transformer_weights";
    int max_len = (argc > 2) ? atoi(argv[2]) : 16;

    printf("=== Flow Model GPU vs CPU differential (L=%d) ===\n", max_len);

    wubumm_flowmodel_t *flow = wubumm_flowmodel_load(flow_dir, max_len);
    if (!flow) { printf("FAIL: load\n"); return 1; }

    int IC = 128, COND = 2048;
    float *latent = (float*)malloc((size_t)IC * max_len * sizeof(float));
    float *condition = (float*)malloc((size_t)COND * max_len * sizeof(float));
    float *latent_gpu = (float*)malloc((size_t)IC * max_len * sizeof(float));
    float *latent_cpu = (float*)malloc((size_t)IC * max_len * sizeof(float));

    srand(42);
    for (int i = 0; i < IC * max_len; i++) latent[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
    for (int i = 0; i < COND * max_len; i++) condition[i] = (float)(rand() % 2000 - 1000) / 5000.0f;
    memcpy(latent_cpu, latent, (size_t)IC * max_len * sizeof(float));
    memcpy(latent_gpu, latent, (size_t)IC * max_len * sizeof(float));

    /* CPU forward */
    clock_t t0 = clock();
    wubumm_flowmodel_forward_cpu(flow, latent_cpu, condition, 0.5f);
    double cpu_t = (double)(clock() - t0) / CLOCKS_PER_SEC;

    /* GPU forward */
    wubumm_gpu_t *gpu = wubumm_gpu_create();
    if (!wubumm_gpu_available(gpu)) {
        printf("NO GPU — cannot differential-test GPU path\n");
        wubumm_gpu_destroy(gpu); wubumm_flowmodel_close(flow);
        return 2;
    }
    wubumm_flowmodel_set_gpu(gpu);
    if (wubumm_flowmodel_gpu_upload_weights(flow) != 0) {
        printf("FAIL: GPU weight upload\n");
        wubumm_gpu_destroy(gpu); wubumm_flowmodel_close(flow);
        return 1;
    }
    wubumm_flowmodel_set_gpu(gpu);  /* re-point (upload may recreate) */
    clock_t t1 = clock();
    wubumm_flowmodel_forward(flow, latent_gpu, condition, 0.5f);
    double gpu_t = (double)(clock() - t1) / CLOCKS_PER_SEC;

    /* compare */
    float maxdiff = 0, rms = 0; int finite = 1;
    for (int i = 0; i < IC * max_len; i++) {
        if (!isfinite(latent_gpu[i]) || !isfinite(latent_cpu[i])) finite = 0;
        float d = fabsf(latent_gpu[i] - latent_cpu[i]);
        if (d > maxdiff) maxdiff = d;
        rms += (double)d * (double)d;
    }
    rms = sqrt(rms / (IC * max_len));

    printf("  CPU: %.3f s | GPU: %.3f s | speedup=%.2fx\n", cpu_t, gpu_t, cpu_t / (gpu_t > 1e-6 ? gpu_t : 1e-6));
    printf("  finite=%d maxdiff=%.6f rms_diff=%.6f\n", finite, maxdiff, rms);
    printf("  GPU first 8: "); for (int i = 0; i < 8; i++) printf("%.5f ", latent_gpu[i]); printf("\n");
    printf("  CPU first 8: "); for (int i = 0; i < 8; i++) printf("%.5f ", latent_cpu[i]); printf("\n");

    int pass = finite && maxdiff < 1e-2;
    printf("\n=== %s ===\n", pass ? "PASS" : "FAIL");

    free(latent); free(condition); free(latent_gpu); free(latent_cpu);
    wubumm_gpu_destroy(gpu);
    wubumm_flowmodel_close(flow);
    return pass ? 0 : 1;
}
