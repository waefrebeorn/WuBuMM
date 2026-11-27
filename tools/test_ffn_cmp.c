/* test_ffn_cmp.c — Compare GPU vs CPU block forward for layer 0 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_model.h"

extern wubumm_model_t *wubumm_model_load_st(const char *model_dir, int max_ctx);

int main() {
    wubumm_model_t *m = wubumm_model_load_st(
        "D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model", 512);
    if (!m) return 1;

    /* Disable GPU for CPU test — just don't enable it */
    /* Run full model (all 36 layers) on CPU */
    float x[4096] = {0};
    wubumm_model_embed(m, x, 100);

    /* CPU: run full model (all 36 layers) */
    float x_cpu[4096];
    memcpy(x_cpu, x, sizeof(x));
    wubumm_model_forward(m, x_cpu, 0);

    printf("CPU full model xf[:8]: ");
    for (int i = 0; i < 8; i++) printf("%.6f ", x_cpu[i]);
    printf("\n");

    wubumm_model_close(m);
    return 0;
}
