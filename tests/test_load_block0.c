#include <stdio.h>
#include <stdlib.h>
#include "wubumm_safetensors.h"

int main() {
    const char *path = "D:/1aivoice/WuBuMM/models/MiniMax-H3/transformer/diffusion_pytorch_model-00001-of-00014.safetensors";
    st_ctx_t *ctx = st_open(path);
    if (!ctx) { printf("FAIL open\n"); return 1; }
    
    const char *names[] = {
        "transformer_blocks.0.attn.to_q.weight",
        "transformer_blocks.0.attn.to_k.weight",
        "transformer_blocks.0.attn.to_v.weight",
        "transformer_blocks.0.attn.to_out.0.weight",
        "transformer_blocks.0.attn.norm_q.weight",
        "transformer_blocks.0.attn.norm_k.weight",
        "transformer_blocks.0.ff.net.0.proj.weight",
        "transformer_blocks.0.ff.net.2.weight",
        "transformer_blocks.0.adaln_proj.linear.weight",
        "transformer_blocks.0.adaln_proj.linear.bias",
        "transformer_blocks.0.norm1.weight",
        "transformer_blocks.0.norm2.weight",
        NULL
    };
    
    for (int i = 0; names[i]; i++) {
        fprintf(stderr, "Loading %s...\n", names[i]);
        const st_tensor_info_t *t = st_find_tensor(ctx, names[i]);
        if (!t) { fprintf(stderr, "  NOT FOUND\n"); continue; }
        fprintf(stderr, "  dtype=%d shape=[%lu,%lu] n=%lu\n", t->dtype, 
                (unsigned long)t->dims[0], (unsigned long)(t->n_dims>1?t->dims[1]:1),
                (unsigned long)t->n_elements);
        float *f32 = st_tensor_to_f32(ctx, t);
        if (f32) {
            fprintf(stderr, "  OK (first elem: %f)\n", f32[0]);
            free(f32);
        } else {
            fprintf(stderr, "  FAIL\n");
        }
    }
    
    st_close(ctx);
    printf("PASS\n");
    return 0;
}
