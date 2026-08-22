/* tools/repro3_gpu.c — plain 2-call GPU forward, no signal tricks.
 * Reliable repro of "crashes on 2nd forward". */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_flowmodel.h"
#include "wubumm_gpu.h"

void wubumm_flowmodel_forward_cpu(wubumm_flowmodel_t *m, float *latent,
                                  const float *condition, float timestep);

int main(int argc, char **argv) {
    const char *wd = (argc > 1) ? argv[1] : "E:/WuBuMM/build/transformer_weights";
    int L = (argc > 2) ? atoi(argv[2]) : 16;

    wubumm_flowmodel_t *flow = wubumm_flowmodel_load(wd, L + 1);
    if (!flow) { fprintf(stderr, "FAIL load\n"); return 1; }
    wubumm_gpu_t *gpu = wubumm_gpu_create();
    if (!wubumm_gpu_available(gpu)) { fprintf(stderr, "NO GPU\n"); return 2; }
    wubumm_flowmodel_set_gpu(gpu);
    if (wubumm_flowmodel_gpu_upload_weights(flow) != 0) { fprintf(stderr, "FAIL upload\n"); return 1; }
    wubumm_flowmodel_set_gpu(gpu);

    int IC = 128, COND = 2048;
    float *lat = (float*)malloc((size_t)IC * L * sizeof(float));
    float *cond = (float*)malloc((size_t)COND * L * sizeof(float));
    srand(42);
    for (int i = 0; i < IC*L; i++) lat[i] = ((float)(rand()%2000-1000))/1000.0f;
    for (int i = 0; i < COND*L; i++) cond[i] = ((float)(rand()%2000-1000))/5000.0f;

    /* PRIMING: test_flowmodel_gpu runs a CPU forward first, and that makes the
     * GPU forward work. Reproduce that to isolate the cross-path dependency. */
    {
        float *cpulat = (float*)malloc((size_t)IC * L * sizeof(float));
        float *cpucond = (float*)malloc((size_t)COND * L * sizeof(float));
        memcpy(cpulat, lat, (size_t)IC*L*sizeof(float));
        memcpy(cpucond, cond, (size_t)COND*L*sizeof(float));
        wubumm_flowmodel_forward_cpu(flow, cpulat, cpucond, 0.5f);
        free(cpulat); free(cpucond);
        fprintf(stderr, "primed with CPU forward\n");
    }

    for (int call = 0; call < 3; call++) {
        fprintf(stderr, "=== forward call %d ===\n", call);
        fflush(stderr);
        wubumm_flowmodel_forward(flow, lat, cond, 0.5f);
        fflush(stderr);
        float s = 0; for (int i = 0; i < IC*L; i++) s += lat[i]*lat[i];
        fprintf(stderr, "  call %d OK, latent rms=%.4f\n", call, sqrtf(s/(IC*L)));
        for (int i = 0; i < IC*L; i++) lat[i] *= 0.7f;
    }
    fprintf(stderr, "ALL CALLS OK\n");
    free(lat); free(cond);
    wubumm_gpu_destroy(gpu);
    wubumm_flowmodel_close(flow);
    return 0;
}
