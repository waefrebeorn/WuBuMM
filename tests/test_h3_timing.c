#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

#include "wubumm_safetensors.h"
#include "wubumm_h3block_vsa.h"

#define HIDDEN 5376
#define HEADS 56
#define HEAD_DIM 128
#define INNER_DIM (HEADS*HEAD_DIM)
#define FFN_DIM 14336
#define TEMB_DIM 8
#define SEQ_LEN 4

double get_time() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

int main() {
    const char *path = "D:/1aivoice/WuBuMM/models/Kijai-H3/minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors";
    st_ctx_t *ctx = st_open(path);
    if (!ctx) { printf("FAIL open\n"); return 1; }
    
    int total_blocks = 0;
    for (int b = 0; b < 52; b++) {
        char name[256];
        snprintf(name, sizeof(name), "blocks.%d.attn.qkv_proj.weight", b);
        if (st_find_tensor(ctx, name)) total_blocks = b + 1;
        else break;
    }
    printf("Blocks: %d\n", total_blocks);
    
    /* Prepare inputs */
    float *x = malloc((size_t)SEQ_LEN * HIDDEN * sizeof(float));
    srand(42);
    for (int i = 0; i < SEQ_LEN * HIDDEN; i++) x[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;
    float *temb = malloc(TEMB_DIM * sizeof(float));
    for (int i = 0; i < TEMB_DIM; i++) temb[i] = sinf(i * 0.5f) * 0.1f;
    int adaln_indices[4] = {0,0,0,0};
    float *rc = calloc((size_t)SEQ_LEN * 96, sizeof(float));
    float *rs = calloc((size_t)SEQ_LEN * 96, sizeof(float));
    float *scratch = malloc(((size_t)SEQ_LEN * INNER_DIM * 6 + 1024*1024) * sizeof(float));
    
    /* Benchmark: load + forward N blocks */
    int bench_blocks = total_blocks < 10 ? total_blocks : 10;
    double t_start = get_time();
    double t_load_total = 0, t_forward_total = 0;
    
    for (int b = 0; b < bench_blocks; b++) {
        char name[256];
        float *to_q, *to_k, *to_v, *to_out_b, *nq_b, *nk_b, *ff1_b, *ff2_b, *ffg_b, *aw_b, *ab_b, *no1_b, *no2_b;
        
        double t0 = get_time();
        
        /* QKV */
        snprintf(name, sizeof(name), "blocks.%d.attn.qkv_proj.weight", b);
        float *qkv = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
        to_q = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
        to_k = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
        to_v = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
        for (int i = 0; i < HIDDEN; i++)
            for (int j = 0; j < INNER_DIM; j++) {
                to_q[j*HIDDEN+i] = qkv[i*3*INNER_DIM+j];
                to_k[j*HIDDEN+i] = qkv[i*3*INNER_DIM+INNER_DIM+j];
                to_v[j*HIDDEN+i] = qkv[i*3*INNER_DIM+2*INNER_DIM+j];
            }
        free(qkv);
        
        snprintf(name, sizeof(name), "blocks.%d.attn.out_proj.weight", b);
        to_out_b = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
        snprintf(name, sizeof(name), "blocks.%d.attn.q_norm.weight", b);
        nq_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
        snprintf(name, sizeof(name), "blocks.%d.attn.k_norm.weight", b);
        nk_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
        
        snprintf(name, sizeof(name), "blocks.%d.mlp.fc1.weight", b);
        float *fc1 = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
        ff1_b = malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
        ffg_b = malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
        for (int i = 0; i < FFN_DIM; i++)
            for (int j = 0; j < HIDDEN; j++) {
                ff1_b[i*HIDDEN+j] = fc1[i*HIDDEN+j];
                ffg_b[i*HIDDEN+j] = fc1[(i+FFN_DIM)*HIDDEN+j];
            }
        free(fc1);
        
        snprintf(name, sizeof(name), "blocks.%d.mlp.fc2.weight", b);
        ff2_b = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
        snprintf(name, sizeof(name), "blocks.%d.adaln_proj.linear.weight", b);
        aw_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
        snprintf(name, sizeof(name), "blocks.%d.adaln_proj.linear.bias", b);
        ab_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
        snprintf(name, sizeof(name), "blocks.%d.norm1.weight", b);
        no1_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
        snprintf(name, sizeof(name), "blocks.%d.norm2.weight", b);
        no2_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
        
        double t1 = get_time();
        t_load_total += (t1 - t0);
        
        wubumm_h3block_vsa_t *block = wubumm_h3block_vsa_init(
            HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
            to_q, to_k, to_v, to_out_b, nq_b, nk_b,
            ff1_b, ff2_b, ffg_b, aw_b, ab_b, no1_b, no2_b, 64, 0.9f);
        
        wubumm_h3block_vsa_forward(block, x, temb, adaln_indices, rc, rs, SEQ_LEN, 96, scratch);
        
        double t2 = get_time();
        t_forward_total += (t2 - t1);
        
        wubumm_h3block_vsa_close(block);
        free(to_q); free(to_k); free(to_v); free(to_out_b); free(nq_b); free(nk_b);
        free(ff1_b); free(ff2_b); free(ffg_b); free(aw_b); free(ab_b); free(no1_b); free(no2_b);
    }
    
    double t_end = get_time();
    
    printf("\n=== BENCHMARK RESULTS ===\n");
    printf("Blocks benchmarked: %d\n", bench_blocks);
    printf("Total time: %.2f sec\n", t_end - t_start);
    printf("Load time: %.2f sec (%.1f ms/block)\n", t_load_total, t_load_total/bench_blocks*1000);
    printf("Forward time: %.2f sec (%.1f ms/block)\n", t_forward_total, t_forward_total/bench_blocks*1000);
    printf("Per-block total: %.1f ms\n", (t_end-t_start)/bench_blocks*1000);
    printf("Estimated 50 blocks: %.1f sec\n", (t_end-t_start)/bench_blocks*50);
    printf("Tokens: %d, Heads: %d, Head dim: %d\n", SEQ_LEN, HEADS, HEAD_DIM);
    
    free(x); free(temb); free(rc); free(rs); free(scratch);
    st_close(ctx);
    return 0;
}
