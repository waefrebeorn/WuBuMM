#include <stdio.h>
#include <stdlib.h>
#include "src/wubumm_st.h"

int main(void) {
    const char *path = "D:/1aivoice/WuBuMM/models/MiniMax-Music3/rvq_depth_decoder/diffusion_pytorch_model.safetensors";
    printf("Opening: %s\n", path);

    wst_ctx_t *ctx = wst_open(path);
    if (!ctx) {
        printf("FAILED to open safetensors file\n");
        return 1;
    }
    printf("Successfully opened!\n");

    int64_t n = wst_n_tensors(ctx);
    printf("Total tensors: %ld\n", n);

    const wst_tensor_t *t = wst_find_tensor(ctx, "audio_embeddings.weight");
    if (!t) {
        printf("FAILED to find audio_embeddings.weight\n");
        printf("Available tensors:\n");
        for (int64_t i = 0; i < n; i++) {
            const wst_tensor_t *t2 = wst_tensor_by_index(ctx, i);
            if (t2) printf("  [%ld] %s\n", i, t2->name);
        }
    } else {
        printf("Found audio_embeddings.weight: name=%s\n", t->name);
        printf("  dtype: %d (WST_BF16=2)\n", t->dtype);
        printf("  n_dims: %d\n", t->n_dims);
        printf("  shape: [");
        for (int i = 0; i < t->n_dims; i++) {
            printf("%llu", t->shape[i]);
            if (i < t->n_dims - 1) printf(", ");
        }
        printf("]\n");
        printf("  n_elements: %llu\n", t->n_elements);
        printf("  offset: %llu\n", t->offset);
    }

    wst_close(ctx);
    return 0;
}
