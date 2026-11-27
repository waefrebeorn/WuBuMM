#include <stdio.h>
#include "wubumm_safetensors.h"

#include <stdlib.h>
int main() {
    const char *path = "D:/1aivoice/WuBuMM/models/MiniMax-H3/transformer/diffusion_pytorch_model-00001-of-00014.safetensors";
    st_ctx_t *ctx = st_open(path);
    if (!ctx) { printf("FAIL open\n"); return 1; }
    
    const char *name = "transformer_blocks.1.adaln_proj.linear.weight";
    const st_tensor_info_t *t = st_find_tensor(ctx, name);
    if (!t) { printf("NOT FOUND: %s\n", name); return 1; }
    
    printf("Tensor: %s\n", name);
    printf("  dtype: %d (0=F32,1=F16,2=BF16)\n", t->dtype);
    printf("  n_dims: %d\n", t->n_dims);
    printf("  dims: [");
    for (int i = 0; i < t->n_dims; i++)
        printf("%s%lu", i ? "," : "", (unsigned long)t->dims[i]);
    printf("]\n");
    printf("  n_elements: %lu\n", (unsigned long)t->n_elements);
    printf("  offset: %lu\n", (unsigned long)t->offset);
    printf("  size: %lu bytes\n", (unsigned long)t->size);
    printf("  expected BF16 size: %lu bytes\n", (unsigned long)(t->n_elements * 2));
    
    printf("Dequantizing to F32...\n");
    float *f32 = st_tensor_to_f32(ctx, t);
    if (f32) {
        printf("  OK! first=%.6f last=%.6f\n", f32[0], f32[t->n_elements-1]);
        free(f32);
    } else {
        printf("  FAIL\n");
    }
    
    st_close(ctx);
    printf("PASS\n");
    return 0;
}
