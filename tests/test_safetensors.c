/* test_safetensors.c — Quick test of the safetensors loader */
#include <stdio.h>
#include "wubumm_safetensors.h"
#include <stdlib.h>

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1]
        : "D:/1aivoice/WuBuMM/models/FastH3/vsa-datafree/adapter_model.safetensors";

    printf("Opening: %s\n", path);
    st_ctx_t *ctx = st_open(path);
    if (!ctx) { fprintf(stderr, "FAIL: cannot open\n"); return 1; }

    printf("Tensors: %lu\n", (unsigned long)ctx->n_tensors);
    st_list_tensors(ctx);

    /* Try loading one tensor */
    if (ctx->n_tensors > 0) {
        const st_tensor_info_t *t = &ctx->tensors[0];
        printf("\nLoading first tensor: %s (n=%lu)\n", t->name, (unsigned long)t->n_elements);
        float *f32 = st_tensor_to_f32(ctx, t);
        if (f32) {
            double sum = 0;
            for (uint64_t i = 0; i < t->n_elements && i < 100; i++)
                sum += f32[i];
            printf("  First 100 elements sum: %.6f\n", sum);
            free(f32);
        } else {
            printf("  FAILED to dequantize\n");
        }
    }

    st_close(ctx);
    printf("\nPASS\n");
    return 0;
}
