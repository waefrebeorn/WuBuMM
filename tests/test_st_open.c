#include <stdio.h>
#include "wubumm_safetensors.h"

int main() {
    const char *path = "D:/1aivoice/WuBuMM/models/MiniMax-H3/transformer/diffusion_pytorch_model-00001-of-00014.safetensors";
    printf("Opening: %s\n", path);
    st_ctx_t *ctx = st_open(path);
    if (!ctx) {
        printf("FAIL: st_open returned NULL\n");
        return 1;
    }
    printf("OK: %lu tensors\n", (unsigned long)ctx->n_tensors);
    st_close(ctx);
    printf("PASS\n");
    return 0;
}
