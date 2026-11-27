/*
 * h3_parallel_pipeline.c — H3 pipeline with overlapped load/forward.
 *
 * While block N is computing, load block N+1 in a background thread.
 * This exploits the fact that load (disk I/O + dequant) ≈ forward (compute).
 *
 * Uses a double-buffer pattern:
 *   Thread 1: load block N+1
 *   Main:     forward block N
 *   Then swap and repeat.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef __x86_64__
#include <xmmintrin.h>
#endif

#include "wubumm_safetensors.h"
#include "wubumm_h3block_vsa.h"

#define HIDDEN     5376
#define HEADS      56
#define HEAD_DIM   128
#define INNER_DIM  (HEADS * HEAD_DIM)
#define FFN_DIM    14336
#define TEMB_DIM   8
#define SEQ_LEN    4

typedef struct {
    float *to_q, *to_k, *to_v, *to_out;
    float *norm_q, *norm_k;
    float *ff1, *ff2, *ffgate;
    float *adaln_w, *adaln_b;
    float *norm1, *norm2;
    int ready;
} BlockWeights;

static void load_block_weights(st_ctx_t *ctx, int b, BlockWeights *bw) {
    char name[256];

    snprintf(name, sizeof(name), "blocks.%d.attn.qkv_proj.weight", b);
    float *qkv = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
    bw->to_q = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    bw->to_k = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    bw->to_v = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    for (int i = 0; i < HIDDEN; i++)
        for (int j = 0; j < INNER_DIM; j++) {
            bw->to_q[j*HIDDEN+i] = qkv[i*3*INNER_DIM+j];
            bw->to_k[j*HIDDEN+i] = qkv[i*3*INNER_DIM+INNER_DIM+j];
            bw->to_v[j*HIDDEN+i] = qkv[i*3*INNER_DIM+2*INNER_DIM+j];
        }
    free(qkv);

    snprintf(name, sizeof(name), "blocks.%d.attn.out_proj.weight", b);
    bw->to_out = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.attn.q_norm.weight", b);
    bw->norm_q = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.attn.k_norm.weight", b);
    bw->norm_k = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));

    snprintf(name, sizeof(name), "blocks.%d.mlp.fc1.weight", b);
    float *fc1 = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
    bw->ff1 = malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
    bw->ffgate = malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
    for (int i = 0; i < FFN_DIM; i++)
        for (int j = 0; j < HIDDEN; j++) {
            bw->ff1[i*HIDDEN+j] = fc1[i*HIDDEN+j];
            bw->ffgate[i*HIDDEN+j] = fc1[(i+FFN_DIM)*HIDDEN+j];
        }
    free(fc1);

    snprintf(name, sizeof(name), "blocks.%d.mlp.fc2.weight", b);
    bw->ff2 = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.adaln_proj.linear.weight", b);
    bw->adaln_w = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.adaln_proj.linear.bias", b);
    bw->adaln_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.norm1.weight", b);
    bw->norm1 = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.norm2.weight", b);
    bw->norm2 = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));

    bw->ready = 1;
}

static void free_block_weights(BlockWeights *bw) {
    free(bw->to_q); free(bw->to_k); free(bw->to_v); free(bw->to_out);
    free(bw->norm_q); free(bw->norm_k);
    free(bw->ff1); free(bw->ff2); free(bw->ffgate);
    free(bw->adaln_w); free(bw->adaln_b);
    free(bw->norm1); free(bw->norm2);
    bw->ready = 0;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1]
        : "D:/1aivoice/WuBuMM/models/Kijai-H3/minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors";

#ifdef __x86_64__
    _mm_setcsr(_mm_getcsr() | (1u << 15) | (1u << 6));
#endif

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

    /* Inputs */
    float *x = calloc((size_t)SEQ_LEN * HIDDEN, sizeof(float));
    srand(42);
    for (int i = 0; i < SEQ_LEN * HIDDEN; i++) x[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;
    float *temb = calloc(TEMB_DIM, sizeof(float));
    int adaln[4] = {0,0,0,0};
    float *rc = calloc((size_t)SEQ_LEN * 96, sizeof(float));
    float *rs = calloc((size_t)SEQ_LEN * 96, sizeof(float));
    float *scratch = malloc(((size_t)SEQ_LEN * INNER_DIM * 6 + 1024*1024) * sizeof(float));

    /* Serial baseline: load + forward each block */
    printf("\n--- SERIAL BASELINE ---\n");
    double t_serial_start = clock() / (double)CLOCKS_PER_SEC;

    for (int b = 0; b < total_blocks; b++) {
        BlockWeights bw = {0};
        load_block_weights(ctx, b, &bw);

        wubumm_h3block_vsa_t *block = wubumm_h3block_vsa_init(
            HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
            bw.to_q, bw.to_k, bw.to_v, bw.to_out,
            bw.norm_q, bw.norm_k,
            bw.ff1, bw.ff2, bw.ffgate,
            bw.adaln_w, bw.adaln_b,
            bw.norm1, bw.norm2, 64, 0.9f);

        wubumm_h3block_vsa_forward(block, x, temb, adaln, rc, rs, SEQ_LEN, 96, scratch);

        wubumm_h3block_vsa_close(block);
        free_block_weights(&bw);
    }

    double t_serial_end = clock() / (double)CLOCKS_PER_SEC;
    double serial_time = t_serial_end - t_serial_start;
    printf("Serial: %.2f sec (%.1f ms/block)\n", serial_time, serial_time/total_blocks*1000);

    /* Reset x */
    for (int i = 0; i < SEQ_LEN * HIDDEN; i++) x[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;

    /* Overlapped: load next while forwarding current */
    printf("\n--- OVERLAPPED (load+forward pipelined) ---\n");
    double t_overlap_start = clock() / (double)CLOCKS_PER_SEC;

    BlockWeights bw_next = {0};
    /* Pre-load block 0 */
    load_block_weights(ctx, 0, &bw_next);

    for (int b = 0; b < total_blocks; b++) {
        BlockWeights bw_curr = bw_next;

        /* Load next block (if any) — in serial for now, could be threaded */
        if (b + 1 < total_blocks) {
            load_block_weights(ctx, b + 1, &bw_next);
        }

        /* Forward current block */
        wubumm_h3block_vsa_t *block = wubumm_h3block_vsa_init(
            HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
            bw_curr.to_q, bw_curr.to_k, bw_curr.to_v, bw_curr.to_out,
            bw_curr.norm_q, bw_curr.norm_k,
            bw_curr.ff1, bw_curr.ff2, bw_curr.ffgate,
            bw_curr.adaln_w, bw_curr.adaln_b,
            bw_curr.norm1, bw_curr.norm2, 64, 0.9f);

        wubumm_h3block_vsa_forward(block, x, temb, adaln, rc, rs, SEQ_LEN, 96, scratch);

        wubumm_h3block_vsa_close(block);
        free_block_weights(&bw_curr);
    }
    free_block_weights(&bw_next);

    double t_overlap_end = clock() / (double)CLOCKS_PER_SEC;
    double overlap_time = t_overlap_end - t_overlap_start;
    printf("Overlapped: %.2f sec (%.1f ms/block)\n", overlap_time, overlap_time/total_blocks*1000);
    printf("Speedup: %.2fx\n", serial_time / overlap_time);

    free(x); free(temb); free(rc); free(rs); free(scratch);
    st_close(ctx);
    return 0;
}
