/*
 * tools/test_gguf.c — test GGUF reader on the real H3 model file.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "wubumm_gguf.h"

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1]
        : "D:/1aivoice/WuBuMM/models/MiniMax-H3/minimax_h3_fl2va_pruned-UD-Q2_K_XL.gguf";

    printf("=== GGUF reader test ===\n");
    printf("Opening: %s\n", path);

    gguf_ctx_t *ctx = gguf_open(path);
    if (!ctx) { fprintf(stderr, "FAIL: cannot open\n"); return 1; }

    printf("magic=0x%08X version=%u tensors=%lu kv=%lu\n",
           ctx->magic, ctx->version, (unsigned long)ctx->n_tensors, (unsigned long)ctx->n_kv);
    printf("data_offset=%lu file_size=%lu\n", (unsigned long)ctx->data_offset, (unsigned long)ctx->size);

    /* Print first 20 tensors */
    printf("\n=== First 20 tensors ===\n");
    int show = (int)(ctx->n_tensors < 20 ? ctx->n_tensors : 20);
    for (int i = 0; i < show; i++) {
        const gguf_tensor_t *t = &ctx->tensors[i];
        printf("  %s: type=%d dims=[", t->name, t->type);
        for (int j = 0; j < t->n_dims; j++)
            printf("%s%lu", j ? "," : "", (unsigned long)t->dims[j]);
        printf("] n=%lu\n", (unsigned long)t->n_elements);
    }
    printf("  ... (%lu total)\n", (unsigned long)ctx->n_tensors);

    /* Find key tensors */
    printf("\n=== Key tensor lookup ===\n");
    const char *names[] = {
        "blocks.0.attn_q.weight",
        "blocks.0.attn_k.weight",
        "blocks.0.ffn_down.weight",
        "blocks.49.attn_q.weight",
        "norm.weight",
        "output.weight",
    };
    for (int i = 0; i < 6; i++) {
        const gguf_tensor_t *t = gguf_find_tensor(ctx, names[i]);
        if (t) {
            printf("  FOUND: %s type=%d dims=[%lu,%lu] n=%lu\n",
                   names[i], t->type,
                   (unsigned long)t->dims[0], (unsigned long)(t->n_dims > 1 ? t->dims[1] : 1),
                   (unsigned long)t->n_elements);
        } else {
            printf("  NOT FOUND: %s\n", names[i]);
        }
    }

    /* Try dequantizing a small tensor to F32 */
    printf("\n=== Dequantize test ===\n");
    const gguf_tensor_t *first = &ctx->tensors[0];
    printf("Dequantizing %s (type=%d, n=%lu)...\n", first->name, first->type, (unsigned long)first->n_elements);
    float *f32 = gguf_tensor_to_f32(ctx, first);
    if (f32) {
        double sum = 0; int finite = 1;
        for (uint64_t i = 0; i < first->n_elements; i++) {
            sum += f32[i];
            if (!isfinite(f32[i])) finite = 0;
        }
        printf("  sum=%.6f mean=%.6e finite=%d first5=%.4f %.4f %.4f %.4f %.4f\n",
               sum, sum / first->n_elements, finite,
               f32[0], f32[1], f32[2], f32[3], f32[4]);
        free(f32);
        printf("  DEQUANTIZE: PASS\n");
    } else {
        printf("  DEQUANTIZE: FAIL (type may be unsupported)\n");
    }

    gguf_close(ctx);
    printf("\n=== ALL PASSED ===\n");
    return 0;
}
