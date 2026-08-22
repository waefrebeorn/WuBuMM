/* tools/asan_flow.c — CPU-only forward under AddressSanitizer to pinpoint
 * the deferred heap corruption (crash after "ALL LAYERS", before return). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_flowmodel.h"

void wubumm_flowmodel_forward_cpu(wubumm_flowmodel_t *m, float *latent,
                                  const float *condition, float timestep);

int main(int argc, char **argv) {
    const char *wd = (argc > 1) ? argv[1] : "E:/WuBuMM/build/transformer_weights";
    int L = (argc > 2) ? atoi(argv[2]) : 16;

    wubumm_flowmodel_t *flow = wubumm_flowmodel_load(wd, L + 1);
    if (!flow) { fprintf(stderr, "FAIL load\n"); return 1; }

    int IC = 128, COND = 2048;
    /* latent must be IC x (max_len) where max_len = L+1 (the flow's sequence len).
     * The forward writes latent[IC * max_len]; undersizing -> OOB write -> heap corruption. */
    int lat_len = IC * (L + 1);
    float *lat = (float*)malloc((size_t)lat_len * sizeof(float));
    int cond_len = (int)(flow->cond) * (L + 1);
    float *cond = (float*)malloc((size_t)cond_len * sizeof(float));
    srand(42);
    for (int i = 0; i < lat_len; i++) lat[i] = ((float)(rand()%2000-1000))/1000.0f;
    for (int i = 0; i < cond_len; i++) cond[i] = ((float)(rand()%2000-1000))/5000.0f;

    fprintf(stderr, "running CPU forward (L=%d)...\n", L);
    wubumm_flowmodel_forward_cpu(flow, lat, cond, 0.5f);
    fprintf(stderr, "CPU forward returned\n");

    float s = 0; for (int i = 0; i < IC*L; i++) s += lat[i]*lat[i];
    fprintf(stderr, "latent rms=%.4f\n", sqrtf(s/(IC*L)));

    free(lat); free(cond);
    wubumm_flowmodel_close(flow);
    fprintf(stderr, "DONE\n");
    return 0;
}
