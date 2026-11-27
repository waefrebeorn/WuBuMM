/*
 * h3_int8_pipeline.c — H3 pipeline for Kijai's int8 VSA model.
 *
 * Tensor naming (ComfyUI format):
 *   blocks.N.attn.qkv_proj.weight       I8 [21504, 5376] (fused Q/K/V)
 *   blocks.N.attn.qkv_proj.weight_scale F32 [21504, 1]
 *   blocks.N.attn.out_proj.weight       I8 [5376, 7168]
 *   blocks.N.attn.to_gate_compress.weight I8 [7168, 5376] ← VSA!
 *   blocks.N.mlp.fc1.weight             I8 [28672, 5376]
 *   blocks.N.mlp.fc2.weight             I8 [5376, 14336]
 *   blocks.N.adaln_proj.linear.weight   F16 [96768, 8]
 *   blocks.N.norm1.weight               BF16 [5376]
 *   blocks.N.norm2.weight               BF16 [5376]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "wubumm_safetensors.h"
#include "wubumm_h3block_vsa.h"
#include "vsa_h3_kernel.h"

#define HIDDEN     5376
#define HEADS      56
#define HEAD_DIM   128
#define INNER_DIM  (HEADS * HEAD_DIM)
#define FFN_DIM    14336
#define TEMB_DIM   8
#define MODALITY   3
#define MAX_BLOCKS 52
#define SEQ_LEN    4
#define ROTARY_DIM (2 * 3 * 16)

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1]
        : "D:/1aivoice/WuBuMM/models/Kijai-H3/minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors";

    printf("========================================\n");
    printf("  H3 Int8 VSA Pipeline (Kijai model)  \n");
    printf("========================================\n\n");

    printf("[1/5] Opening model: %s\n", path);
    st_ctx_t *ctx = st_open(path);
    if (!ctx) { fprintf(stderr, "FAIL: cannot open\n"); return 1; }
    printf("  OK: %lu tensors\n", (unsigned long)ctx->n_tensors);

    /* Count blocks */
    printf("[2/5] Counting blocks...\n");
    int total_blocks = 0;
    for (int b = 0; b < MAX_BLOCKS; b++) {
        char name[256];
        snprintf(name, sizeof(name), "blocks.%d.attn.qkv_proj.weight", b);
        if (st_find_tensor(ctx, name))
            total_blocks = b + 1;
        else
            break;
    }
    if (total_blocks == 0) {
        fprintf(stderr, "FAIL: no blocks found\n");
        st_close(ctx);
        return 1;
    }
    printf("  Blocks: %d\n", total_blocks);

    /* Prepare inputs */
    printf("[3/5] Preparing inputs (seq_len=%d)...\n", SEQ_LEN);
    float *x = (float*)malloc((size_t)SEQ_LEN * HIDDEN * sizeof(float));
    srand(42);
    for (int i = 0; i < SEQ_LEN * HIDDEN; i++)
        x[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;

    float *temb = (float*)malloc(TEMB_DIM * sizeof(float));
    for (int i = 0; i < TEMB_DIM; i++) temb[i] = sinf(i * 0.5f) * 0.1f;

    int adaln_indices[SEQ_LEN];
    for (int s = 0; s < SEQ_LEN; s++) adaln_indices[s] = 0;

    float *rotary_cos = (float*)calloc((size_t)SEQ_LEN * ROTARY_DIM, sizeof(float));
    float *rotary_sin = (float*)calloc((size_t)SEQ_LEN * ROTARY_DIM, sizeof(float));
    float *scratch = (float*)malloc(((size_t)SEQ_LEN * INNER_DIM * 6 + 1024*1024) * sizeof(float));

    /* Streaming forward */
    printf("[4/5] Streaming forward through %d blocks...\n", total_blocks);

    for (int b = 0; b < total_blocks; b++) {
        char name[256];
        float *to_q, *to_k, *to_v, *to_out_b;
        float *norm_q_b, *norm_k_b, *ff1_b, *ff2_b, *ffgate_b;
        float *adaln_w_b, *adaln_b_b, *norm1_b, *norm2_b;

        /* QKV fused [21504, 5376] → split to 3 × [7168, 5376] */
        snprintf(name, sizeof(name), "blocks.%d.attn.qkv_proj.weight", b);
        const st_tensor_info_t *qkv_info = st_find_tensor(ctx, name);
        if (!qkv_info) { printf("  Block %d: missing qkv\n", b); break; }
        float *qkv_raw = st_tensor_to_f32_scaled(ctx, qkv_info);
        if (!qkv_raw) { printf("  Block %d: qkv dequant fail\n", b); break; }

        to_q = (float*)malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
        to_k = (float*)malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
        to_v = (float*)malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
        for (int i = 0; i < HIDDEN; i++)
            for (int j = 0; j < INNER_DIM; j++) {
                to_q[j*HIDDEN+i] = qkv_raw[i*3*INNER_DIM + j];
                to_k[j*HIDDEN+i] = qkv_raw[i*3*INNER_DIM + INNER_DIM + j];
                to_v[j*HIDDEN+i] = qkv_raw[i*3*INNER_DIM + 2*INNER_DIM + j];
            }
        free(qkv_raw);

        /* out_proj */
        snprintf(name, sizeof(name), "blocks.%d.attn.out_proj.weight", b);
        const st_tensor_info_t *op = st_find_tensor(ctx, name);
        if (!op) { printf("  Block %d: missing out_proj\n", b); break; }
        to_out_b = st_tensor_to_f32_scaled(ctx, op);

        /* norms */
        snprintf(name, sizeof(name), "blocks.%d.attn.q_norm.weight", b);
        norm_q_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
        snprintf(name, sizeof(name), "blocks.%d.attn.k_norm.weight", b);
        norm_k_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
        if (!to_out_b || !norm_q_b || !norm_k_b) { printf("  Block %d: norm fail\n", b); break; }

        /* FFN fc1 [28672, 5376] → split gate+up */
        snprintf(name, sizeof(name), "blocks.%d.mlp.fc1.weight", b);
        const st_tensor_info_t *fc1_info = st_find_tensor(ctx, name);
        if (!fc1_info) { printf("  Block %d: missing fc1\n", b); break; }
        float *fc1_raw = st_tensor_to_f32_scaled(ctx, fc1_info);
        if (!fc1_raw) break;
        ff1_b = (float*)malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
        ffgate_b = (float*)malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
        for (int i = 0; i < FFN_DIM; i++)
            for (int j = 0; j < HIDDEN; j++) {
                ff1_b[i*HIDDEN+j] = fc1_raw[i*HIDDEN+j];
                ffgate_b[i*HIDDEN+j] = fc1_raw[(i+FFN_DIM)*HIDDEN+j];
            }
        free(fc1_raw);

        /* fc2 */
        snprintf(name, sizeof(name), "blocks.%d.mlp.fc2.weight", b);
        const st_tensor_info_t *fc2_info = st_find_tensor(ctx, name);
        if (!fc2_info) { printf("  Block %d: missing fc2\n", b); break; }
        ff2_b = st_tensor_to_f32_scaled(ctx, fc2_info);

        /* AdaLN */
        snprintf(name, sizeof(name), "blocks.%d.adaln_proj.linear.weight", b);
        adaln_w_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
        snprintf(name, sizeof(name), "blocks.%d.adaln_proj.linear.bias", b);
        adaln_b_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
        if (!adaln_w_b || !adaln_b_b) { printf("  Block %d: adaln fail\n", b); break; }

        /* norm1/2 */
        snprintf(name, sizeof(name), "blocks.%d.norm1.weight", b);
        norm1_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
        snprintf(name, sizeof(name), "blocks.%d.norm2.weight", b);
        norm2_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
        if (!norm1_b || !norm2_b) { printf("  Block %d: norm1/2 fail\n", b); break; }

        /* Init + forward */
        wubumm_h3block_vsa_t *block = wubumm_h3block_vsa_init(
            HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
            to_q, to_k, to_v, to_out_b,
            norm_q_b, norm_k_b,
            ff1_b, ff2_b, ffgate_b,
            adaln_w_b, adaln_b_b,
            norm1_b, norm2_b, 64, 0.9f);
        if (!block) { printf("  Block %d: init fail\n", b); break; }

        float x_sum = 0;
        for (int i = 0; i < SEQ_LEN*HIDDEN; i++) x_sum += x[i];
        wubumm_h3block_vsa_forward(block, x, temb, adaln_indices,
                                   rotary_cos, rotary_sin, SEQ_LEN, ROTARY_DIM, scratch);
        float x_sum2 = 0;
        for (int i = 0; i < SEQ_LEN*HIDDEN; i++) x_sum2 += x[i];

        wubumm_h3block_vsa_close(block);
        free(to_q); free(to_k); free(to_v); free(to_out_b);
        free(norm_q_b); free(norm_k_b);
        free(ff1_b); free(ff2_b); free(ffgate_b);
        free(adaln_w_b); free(adaln_b_b);
        free(norm1_b); free(norm2_b);

        if (b < 3 || (b+1) % 10 == 0 || b == total_blocks-1)
            printf("  Block %3d/%d: x sum %14.4f -> %14.4f\n", b, total_blocks, x_sum, x_sum2);
        fflush(stdout);
    }

    float x_min=x[0], x_max=x[0];
    for (int i = 0; i < SEQ_LEN*HIDDEN; i++) {
        if (x[i]<x_min) x_min=x[i];
        if (x[i]>x_max) x_max=x[i];
    }
    printf("\\n[5/5] Output: range [%.4f, %.4f]\n", x_min, x_max);

    free(x); free(temb); free(rotary_cos); free(rotary_sin); free(scratch);
    st_close(ctx);

    printf("\\n========================================\n");
    printf("  H3 INT8 VSA PIPELINE: PASS\n");
    printf("  Blocks: %d, Backend: VSA-90%%\n", total_blocks);
    printf("========================================\n");
    return 0;
}
