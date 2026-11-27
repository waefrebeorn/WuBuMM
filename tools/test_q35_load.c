#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "wubumm_gguf.h"

const char *type_name(uint32_t t) {
    switch (t) {
        case 0: return "F32"; case 1: return "F16"; case 2: return "Q4_0"; case 3: return "Q4_1";
        case 4: return "Q5_0"; case 5: return "Q5_1"; case 6: return "Q8_0"; case 7: return "Q8_1";
        case 8: return "Q2_K"; case 9: return "Q3_K"; case 10: return "Q4_K"; case 11: return "Q5_K";
        case 12: return "Q6_K"; case 13: return "Q8_K"; case 14: return "I8"; case 15: return "I16";
        case 16: return "I32"; case 18: return "BF16"; default: return "???";
    }
}

int main(void) {
    const char *path = "E:/WuBuMM/weights/Qwen3.5-0.8B/Qwen3.5-0.8B-Q5_K_M.gguf";
    gguf_ctx_t *ctx = gguf_open(path);
    if (!ctx) { fprintf(stderr, "FAILED open\n"); return 1; }
    printf("GGUF opened: %llu tensors, %llu kv pairs\n", ctx->n_tensors, ctx->n_kv);
    printf("First 10 tensors:\n");
    for (uint64_t i = 0; i < ctx->n_tensors && i < 10; ++i) {
        const gguf_tensor_t *t = &ctx->tensors[i];
        printf("  [%llu] %s t=%s dims=", i, t->name, type_name(t->type));
        for (int d = 0; d < t->n_dims; ++d)
            printf("%s%llu", d ? "x" : "", t->dims[d]);
        printf(" n=%llu off=%llu\n", t->n_elements, t->offset);
    }
    printf("Last 5 tensors:\n");
    for (uint64_t i = ctx->n_tensors - 5; i < ctx->n_tensors; ++i) {
        const gguf_tensor_t *t = &ctx->tensors[i];
        printf("  [%llu] %s t=%s dims=", i, t->name, type_name(t->type));
        for (int d = 0; d < t->n_dims; ++d)
            printf("%s%llu", d ? "x" : "", t->dims[d]);
        printf("\n");
    }
    gguf_close(ctx);
    printf("DONE — GGUF loaded + closed cleanly\n");
    return 0;
}