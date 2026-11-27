#include <stdio.h>
#include <stdlib.h>
#include "wubumm_safetensors.h"
#include "wubumm_h3block_vsa.h"

#define HIDDEN 5376
#define HEADS 56
#define HEAD_DIM 128
#define INNER_DIM (HEADS*HEAD_DIM)
#define FFN_DIM 14336
#define TEMB_DIM 2688

int main() {
    const char *path = "D:/1aivoice/WuBuMM/models/MiniMax-H3/transformer/diffusion_pytorch_model-00001-of-00014.safetensors";
    st_ctx_t *ctx = st_open(path);
    if (!ctx) { printf("FAIL open\n"); return 1; }
    
    int b = 1;
    char name[256];
    float *to_q, *to_k, *to_v, *to_out, *nq, *nk, *ff1, *ff2, *ffg, *aw, *ab, *no1, *no2;
    
    #define LOAD(dst, bnum, tname) do { \
        snprintf(name, sizeof(name), "transformer_blocks.%d.%s", bnum, tname); \
        const st_tensor_info_t *t = st_find_tensor(ctx, name); \
        if (!t) { printf("MISSING: %s\n", name); return 1; } \
        printf("Loading %s [%lu,%lu]...\n", name, (unsigned long)t->dims[0], (unsigned long)(t->n_dims>1?t->dims[1]:1)); \
        dst = st_tensor_to_f32(ctx, t); \
        if (!dst) { printf("FAIL: %s\n", name); return 1; } \
        printf("  OK\n"); \
    } while(0)
    
    LOAD(to_q, b, "attn.to_q.weight");
    LOAD(to_k, b, "attn.to_k.weight");
    LOAD(to_v, b, "attn.to_v.weight");
    LOAD(to_out, b, "attn.to_out.0.weight");
    LOAD(nq, b, "attn.norm_q.weight");
    LOAD(nk, b, "attn.norm_k.weight");
    
    LOAD(ff1, b, "ff.net.0.proj.weight");
    /* Split ff1 into gate+up */
    float *fc1_raw = ff1;
    ff1 = malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
    ffg = malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
    for (int i = 0; i < FFN_DIM; i++)
        for (int j = 0; j < HIDDEN; j++) {
            ff1[i*HIDDEN+j] = fc1_raw[i*HIDDEN+j];
            ffg[i*HIDDEN+j] = fc1_raw[(i+FFN_DIM)*HIDDEN+j];
        }
    free(fc1_raw);
    
    LOAD(ff2, b, "ff.net.2.weight");
    LOAD(aw, b, "adaln_proj.linear.weight");
    LOAD(ab, b, "adaln_proj.linear.bias");
    LOAD(no1, b, "norm1.weight");
    LOAD(no2, b, "norm2.weight");
    
    printf("All tensors loaded. Init block...\n");
    wubumm_h3block_vsa_t *block = wubumm_h3block_vsa_init(
        HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
        to_q, to_k, to_v, to_out, nq, nk,
        ff1, ff2, ffg, aw, ab, no1, no2, 64, 0.9f);
    
    if (!block) { printf("FAIL init\n"); return 1; }
    printf("Block init OK!\n");
    
    /* Forward */
    int seq_len = 4;
    float *x = calloc((size_t)seq_len * HIDDEN, sizeof(float));
    float *temb = calloc(TEMB_DIM, sizeof(float));
    int adaln_indices[4] = {0,0,0,0};
    float *rc = calloc((size_t)seq_len * 96, sizeof(float));
    float *rs = calloc((size_t)seq_len * 96, sizeof(float));
    size_t scratch_sz = (size_t)seq_len * INNER_DIM * 6 + 1024*1024;
    float *scratch = malloc(scratch_sz * sizeof(float));
    
    printf("Running forward...\n");
    wubumm_h3block_vsa_forward(block, x, temb, adaln_indices, rc, rs, seq_len, 96, scratch);
    printf("Forward OK! x[0]=%f\n", x[0]);
    
    wubumm_h3block_vsa_close(block);
    free(x); free(temb); free(rc); free(rs); free(scratch);
    free(to_q); free(to_k); free(to_v); free(to_out); free(nq); free(nk);
    free(ff1); free(ff2); free(ffg); free(aw); free(ab); free(no1); free(no2);
    st_close(ctx);
    printf("PASS\n");
    return 0;
}
