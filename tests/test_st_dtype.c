/* test_st_dtype.c — verify the engine's own safetensors parser against a file we wrote.
 *
 * Regression for a real bug: parse_dtype() tested `len==3` for the two-character "I8", so
 * every INT8 tensor silently parsed as F32. Nothing caught it because no checkpoint shipped
 * I8 tensors until the INT8 overlay. This test opens an overlay and asserts the dtype.
 *
 * build: cl /nologo /std:c11 test_st_dtype.c src\wubumm_st.c
 */
#include <stdio.h>
#include <string.h>
#include "src/wubumm_st.h"

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "build/i8_block0.safetensors";
    wst_ctx_t *ctx = wst_open(path);
    if (!ctx) { fprintf(stderr, "FAIL: cannot open %s\n", path); return 1; }

    printf("file: %s\n", path);
    printf("tensors: %lld\n", (long long)wst_n_tensors(ctx));

    const char *want[] = { "blocks.0.attn.qkv_proj.weight", "blocks.0.attn.qkv_proj.weight_scale" };
    int fails = 0;
    for (int i = 0; i < 2; i++) {
        const wst_tensor_t *t = wst_find_tensor(ctx, want[i]);
        if (!t) { printf("  MISSING %s\n", want[i]); fails++; continue; }
        const char *dn = "?";
        switch (t->dtype) {
            case WST_I8: dn = "I8"; break;
            case WST_F32: dn = "F32"; break;
            case WST_F16: dn = "F16"; break;
            case WST_BF16: dn = "BF16"; break;
            default: dn = "other"; break;
        }
        printf("  %-44s dtype=%-5s dims=%d elems=%llu\n",
               t->name, dn, t->n_dims, (unsigned long long)t->n_elements);
        int expect_i8 = (i == 0);
        if (expect_i8 && t->dtype != WST_I8) { printf("    FAIL: expected I8, parsed as %s\n", dn); fails++; }
        if (!expect_i8 && t->dtype != WST_F32) { printf("    FAIL: expected F32, parsed as %s\n", dn); fails++; }
    }
    wst_close(ctx);
    printf(fails ? "RESULT: FAIL (%d)\n" : "RESULT: PASS\n", fails);
    return fails ? 1 : 0;
}
