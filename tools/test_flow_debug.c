/* test_flow_debug.c — Test flow model with simple input */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "wubumm_flowmodel.h"

extern wubumm_flowmodel_t *wubumm_flowmodel_load(const char *d, int ml);

int main(int argc, char **argv) {
    const char *flow_dir = argc > 1 ? argv[1] : "D:/WuBuMM_build/transformer_weights";
    int n_frames = 16;

    printf("=== Flow Model Debug ===\n");
    printf("Loading from %s\n", flow_dir);

    wubumm_flowmodel_t *flow = wubumm_flowmodel_load(flow_dir, n_frames);
    if (!flow) { printf("FAIL\n"); return 1; }
    printf("Loaded OK (max_len=%d)\n", flow->max_len);

    /* Create simple input */
    float *latent = calloc(128 * n_frames, sizeof(float));
    float *condition = calloc(2048 * n_frames, sizeof(float));
    for (int i = 0; i < 128 * n_frames; i++)
        latent[i] = 0.1f * ((float)(i % 100) / 100.0f - 0.5f);
    for (int i = 0; i < 2048 * n_frames; i++)
        condition[i] = 0.01f * ((float)(i % 100) / 100.0f - 0.5f);

    printf("Running forward (t=0.5)...\n");
    fflush(stdout);
    wubumm_flowmodel_forward(flow, latent, condition, 0.5f);
    printf("Forward done\n");

    /* Check output */
    int finite = 1; double rms = 0;
    for (int i = 0; i < 128 * n_frames; i++) {
        if (!isfinite(latent[i])) finite = 0;
        rms += (double)latent[i]*latent[i];
    }
    rms = sqrt(rms/(128*n_frames));
    printf("Output: finite=%d rms=%.6f\n", finite, rms);

    /* Run a few denoise steps */
    printf("Running 3 denoise steps...\n");
    for (int step = 0; step < 3; step++) {
        float sigma = 1.0f - (float)step / 10.0f;
        float sigma_next = 1.0f - (float)(step+1) / 10.0f;
        float t = 1.0f - sigma;
        float r = (sigma > 1e-8f) ? sigma_next / sigma : 0.0f;

        float *tmp = malloc(128 * n_frames * sizeof(float));
        memcpy(tmp, latent, 128 * n_frames * sizeof(float));
        wubumm_flowmodel_forward(flow, tmp, condition, t);

        for (int i = 0; i < 128 * n_frames; i++) {
            float x0 = latent[i] + sigma * tmp[i];
            latent[i] = r * latent[i] + (1.0f - r) * x0;
        }
        free(tmp);

        finite = 1; rms = 0;
        for (int i = 0; i < 128 * n_frames; i++) {
            if (!isfinite(latent[i])) finite = 0;
            rms += (double)latent[i]*latent[i];
        }
        rms = sqrt(rms/(128*n_frames));
        printf("  Step %d: finite=%d rms=%.6f\n", step, finite, rms);
    }

    printf("=== DONE ===\n");
    free(latent); free(condition);
    wubumm_flowmodel_close(flow);
    return 0;
}
