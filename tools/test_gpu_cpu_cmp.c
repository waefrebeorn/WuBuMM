/* test_gpu_cpu_cmp.c — Compare GPU vs CPU for layer 0 only */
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

    /* Embed token 100 */
    float x[4096] = {0};
    wubumm_model_embed(m, x, 100);
    printf("Embed[:8]: ");
    for (int i = 0; i < 8; i++) printf("%.6f ", x[i]);
    printf("\n\n");

    /* CPU: run layer 0 only via model_forward with GPU disabled */
    float x_cpu[4096];
    memcpy(x_cpu, x, sizeof(x));
    /* Call the internal CPU forward directly — use model_forward which checks GPU state */
    /* Since GPU is not enabled, this uses CPU */
    wubumm_model_forward(m, x_cpu, 0);
    printf("CPU after 36 layers xf[:8]: ");
    for (int i = 0; i < 8; i++) printf("%.6f ", x_cpu[i]);
    printf("\n");

    wubumm_model_close(m);
    return 0;
}
