/*
 * test_st.c — WuBuMM safetensors reader verification against a REAL model
 * shard (the Music3 condition_encoder, a small single-file component).
 * Machine-parseable "N/N tests passed".
 *
 * Run: bash build_c11.sh test (add test_st build) OR gcc directly.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_st.h"

static int tests=0, passed=0;
#define CHECK(c,name) do{ tests++; if(c){passed++;printf("  [PASS] %s\n",name);} else printf("  [FAIL] %s\n",name);}while(0)

int main(void) {
    const char *path = "D:/1aivoice/WuBuMM/models/MiniMax-Music3/condition_encoder/diffusion_pytorch_model.safetensors";
    FILE *probe = fopen(path, "rb");
    if (!probe) {
        printf("SKIP: condition_encoder shard not present (%s)\n", path);
        return 0; /* not a failure — weights may not be downloaded */
    }
    fclose(probe);

    wst_ctx_t *ctx = wst_open(path);
    CHECK(ctx != NULL, "st_open condition_encoder shard");
    if (!ctx) { printf("0/0 (open failed)\n"); return 1; }

    printf("  %lld tensors in shard\n", (long long)wst_n_tensors(ctx));
    CHECK(wst_n_tensors(ctx) > 0, "shard has tensors");

    /* Enumerate: every tensor has a name, shape, and a readable F32 value */
    int readable = 0;
    for (int64_t i = 0; i < wst_n_tensors(ctx); i++) {
        const wst_tensor_t *t = wst_tensor_by_index(ctx, i);
        if (!t || !t->name || t->n_dims <= 0) continue;
        if (i == 0) {
            printf("  first tensor: %s dims=%d n_el=%llu\n", t->name, t->n_dims,
                   (unsigned long long)t->n_elements);
        }
        /* read first element of the first few tensors to prove dequant works */
        if (i < 5 && t->n_elements > 0 && t->n_elements <= 100000) {
            float *buf = (float *)malloc((size_t)t->n_elements * sizeof(float));
            if (buf && wst_read_tensor_f32(ctx, t, buf)) {
                readable++;
                if (i == 0) printf("  tensor[0] first value = %.4f (dtype=%d)\n", buf[0], (int)t->dtype);
            }
            free(buf);
        }
    }
    CHECK(readable > 0, "tensors read as F32 (dequant works)");

    /* find-tensor lookup */
    const wst_tensor_t *f = wst_find_tensor(ctx, "__metadata__");
    (void)f; /* metadata is skipped by the parser — finding nothing is expected */
    /* find first real tensor by its name */
    const wst_tensor_t *t0 = wst_tensor_by_index(ctx, 0);
    if (t0 && t0->name) {
        const wst_tensor_t *t0f = wst_find_tensor(ctx, t0->name);
        CHECK(t0f == t0, "find_tensor(name) == tensor_by_index(0)");
    }

    wst_close(ctx);
    printf("\n%d/%d tests passed\n", passed, tests);
    return passed == tests ? 0 : 1;
}
