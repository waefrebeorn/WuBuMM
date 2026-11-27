#include <stdio.h>
#include "wubumm_safetensors.h"

int main() {
    const char *dir = "D:/1aivoice/WuBuMM/models/MiniMax-H3/transformer";
    char path[1024];
    for (int i = 1; i <= 14; i++) {
        snprintf(path, sizeof(path), "%s/diffusion_pytorch_model-%05d-of-00014.safetensors", dir, i);
        fprintf(stderr, "Shard %d: opening...\n", i);
        st_ctx_t *ctx = st_open(path);
        if (!ctx) {
            fprintf(stderr, "Shard %d: FAILED\n", i);
            continue;
        }
        fprintf(stderr, "Shard %d: OK (%lu tensors)\n", i, (unsigned long)ctx->n_tensors);
        st_close(ctx);
    }
    printf("ALL DONE\n");
    return 0;
}
