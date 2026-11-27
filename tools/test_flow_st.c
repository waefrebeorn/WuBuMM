/* test_flow_st.c — Test loading flow transformer from safetensors */
#include <stdio.h>
#include <stdlib.h>
#include "wubumm_flowmodel.h"

extern wubumm_flowmodel_t *wubumm_flowmodel_load_st(const char *dir, int max_len);

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1]
        : "D:/1aivoice/WuBuMM/models/MiniMax-Music3/transformer";
    
    fprintf(stderr, "=== Flow Transformer Load from Safetensors ===\n");
    wubumm_flowmodel_t *m = wubumm_flowmodel_load_st(dir, 678);
    if (!m) { fprintf(stderr, "FAILED\n"); return 1; }
    
    fprintf(stderr, "\n=== Running forward pass ===\n");
    int len = 10;
    int concat = 2 * 128 + 2048;
    float *latent = calloc(128 * len, sizeof(float));
    float *cond = calloc(2048 * len, sizeof(float));
    
    /* Fill with small random-ish values */
    for (int i = 0; i < 128 * len; i++) latent[i] = (float)(i % 100) * 0.001f;
    for (int i = 0; i < 2048 * len; i++) cond[i] = (float)(i % 100) * 0.0001f;
    
    wubumm_flowmodel_forward_cpu(m, latent, cond, 0.5f);
    
    fprintf(stderr, "Output: latent[0]=%f latent[1]=%f latent[2]=%f\n",
            latent[0], latent[1], latent[2]);
    
    free(latent); free(cond);
    wubumm_flowmodel_close(m);
    fprintf(stderr, "\n=== DONE ===\n");
    return 0;
}
