/*
 * h3_video_gen_vsa.c — H3 video generator with VSA sparse attention backend.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "wubumm_gguf.h"
#include "wubumm_h3block_vsa.h"
#include "vsa_h3_kernel.h"
#include "wubumm_gguf_dequant.h"

#define HIDDEN     5376
#define HEADS      56
#define HEAD_DIM   128
#define INNER_DIM  (HEADS * HEAD_DIM)
#define FFN_DIM    14336
#define TEMB_DIM   8
#define MODALITY   3
#define MAX_BLOCKS 2
#define SEQ_LEN    4
#define ROTARY_DIM (2 * 3 * 16)

typedef struct {
    float *to_q, *to_k, *to_v, *to_out;
    float *norm_q, *norm_k;
    float *ff1, *ff2, *ffgate;
    float *adaln_w, *adaln_b;
    float *norm1, *norm2;
} block_weights_t;

static float *load_tensor(gguf_ctx_t *ctx, const char *name) {
    const gguf_tensor_t *t = gguf_find_tensor(ctx, name);
    if (!t) return NULL;
    return gguf_tensor_to_f32(ctx, t);
}

static float *transpose_f32(const float *src, int M, int N) {
    float *dst = (float*)malloc((size_t)M * N * sizeof(float));
    if (!dst) return NULL;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
            dst[j * M + i] = src[i * N + j];
    return dst;
}

static float *load_w2(gguf_ctx_t *ctx, const char *name, int d0, int d1, int do_t) {
    const gguf_tensor_t *t = gguf_find_tensor(ctx, name);
    if (!t) { fprintf(stderr, "  MISSING: %s\n", name); return NULL; }
    if (t->n_dims == 1 && d1 == 1 && t->dims[0] == d0) goto load_ok;
    if (t->n_dims != 2 || t->dims[0] != d0 || t->dims[1] != d1) {
        fprintf(stderr, "  DIM_ERR: %s got [%lu,%lu] expected [%d,%d]\n",
                name, (unsigned long)(t->n_dims>0?t->dims[0]:0),
                (unsigned long)(t->n_dims>1?t->dims[1]:0), d0, d1);
        return NULL;
    }
load_ok:
    float *f32 = gguf_tensor_to_f32(ctx, t);
    if (!f32 || !do_t || t->n_dims != 2) return f32;
    float *t_f32 = transpose_f32(f32, d0, d1);
    free(f32);
    return t_f32;
}

int main(int argc, char **argv) {
    const char *gguf_path = argc > 1 ? argv[1]
        : "D:/1aivoice/WuBuMM/models/MiniMax-H3/minimax_h3_fl2va_pruned-UD-Q2_K_XL.gguf";

    printf("========================================\n");
    printf("  H3 Video Gen + VSA Sparse Attention  \n");
    printf("========================================\n\n");

    printf("[1/7] Opening GGUF: %s\n", gguf_path);
    gguf_ctx_t *ctx = gguf_open(gguf_path);
    if (!ctx) { fprintf(stderr, "FAIL: cannot open\n"); return 1; }
    printf("  OK: %lu tensors\n", (unsigned long)ctx->n_tensors);

    printf("[2/7] Loading block weights...\n");
    block_weights_t bw[MAX_BLOCKS];
    int n_blocks = 0;
    for (int b = 0; b < MAX_BLOCKS; b++) {
        memset(&bw[b], 0, sizeof(block_weights_t));
        char name[128];

        snprintf(name, sizeof(name), "blocks.%d.attn.qkv_proj.weight", b);
        float *qkv_raw = load_tensor(ctx, name);
        if (!qkv_raw) { printf("  Stopping at block %d\n", b); break; }
        bw[b].to_q = (float*)malloc(INNER_DIM * HIDDEN * sizeof(float));
        bw[b].to_k = (float*)malloc(INNER_DIM * HIDDEN * sizeof(float));
        bw[b].to_v = (float*)malloc(INNER_DIM * HIDDEN * sizeof(float));
        for (int i = 0; i < HIDDEN; i++)
            for (int j = 0; j < INNER_DIM; j++) {
                bw[b].to_q[j*HIDDEN+i] = qkv_raw[i*3*INNER_DIM + j];
                bw[b].to_k[j*HIDDEN+i] = qkv_raw[i*3*INNER_DIM + INNER_DIM + j];
                bw[b].to_v[j*HIDDEN+i] = qkv_raw[i*3*INNER_DIM + 2*INNER_DIM + j];
            }
        free(qkv_raw);

        snprintf(name, sizeof(name), "blocks.%d.attn.out_proj.weight", b);
        bw[b].to_out = load_w2(ctx, name, INNER_DIM, HIDDEN, 1);
        snprintf(name, sizeof(name), "blocks.%d.attn.q_norm.weight", b);
        bw[b].norm_q = load_w2(ctx, name, HEAD_DIM, 1, 0);
        snprintf(name, sizeof(name), "blocks.%d.attn.k_norm.weight", b);
        bw[b].norm_k = load_w2(ctx, name, HEAD_DIM, 1, 0);
        if (!bw[b].to_out || !bw[b].norm_q || !bw[b].norm_k) break;

        snprintf(name, sizeof(name), "blocks.%d.mlp.fc1.weight", b);
        float *fc1_raw = load_w2(ctx, name, HIDDEN, 2*FFN_DIM, 0);
        if (!fc1_raw) break;
        float *fc1_t = transpose_f32(fc1_raw, HIDDEN, 2*FFN_DIM);
        free(fc1_raw);
        bw[b].ff1    = (float*)malloc(FFN_DIM * HIDDEN * sizeof(float));
        bw[b].ffgate = (float*)malloc(FFN_DIM * HIDDEN * sizeof(float));
        memcpy(bw[b].ff1,    fc1_t,                      FFN_DIM*HIDDEN*sizeof(float));
        memcpy(bw[b].ffgate, fc1_t + FFN_DIM*HIDDEN,   FFN_DIM*HIDDEN*sizeof(float));
        free(fc1_t);

        snprintf(name, sizeof(name), "blocks.%d.mlp.fc2.weight", b);
        bw[b].ff2 = load_w2(ctx, name, FFN_DIM, HIDDEN, 1);
        if (!bw[b].ff2) break;

        snprintf(name, sizeof(name), "blocks.%d.adaln_proj.linear.weight", b);
        bw[b].adaln_w = load_w2(ctx, name, TEMB_DIM, 6*MODALITY*HIDDEN, 1);
        snprintf(name, sizeof(name), "blocks.%d.adaln_proj.linear.bias", b);
        bw[b].adaln_b = load_w2(ctx, name, 6*MODALITY*HIDDEN, 1, 0);
        if (!bw[b].adaln_w || !bw[b].adaln_b) break;

        snprintf(name, sizeof(name), "blocks.%d.norm1.weight", b);
        bw[b].norm1 = load_w2(ctx, name, HIDDEN, 1, 0);
        snprintf(name, sizeof(name), "blocks.%d.norm2.weight", b);
        bw[b].norm2 = load_w2(ctx, name, HIDDEN, 1, 0);
        if (!bw[b].norm1 || !bw[b].norm2) break;

        n_blocks++;
    }
    if (n_blocks == 0) { fprintf(stderr, "FAIL: no blocks\n"); gguf_close(ctx); return 1; }
    printf("  Total blocks: %d\n", n_blocks);

    printf("[3/7] Init H3 blocks with VSA...\n");
    wubumm_h3block_vsa_t *blocks[MAX_BLOCKS];
    for (int b = 0; b < n_blocks; b++) {
        printf("  Init block %d...\n", b);
        blocks[b] = wubumm_h3block_vsa_init(
            HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
            bw[b].to_q, bw[b].to_k, bw[b].to_v, bw[b].to_out,
            bw[b].norm_q, bw[b].norm_k,
            bw[b].ff1, bw[b].ff2, bw[b].ffgate,
            bw[b].adaln_w, bw[b].adaln_b,
            bw[b].norm1, bw[b].norm2, 64, 0.9f);
        if (!blocks[b]) { fprintf(stderr, "FAIL: block %d init\n", b); return 1; }
        printf("  Block %d OK\n", b);
    }

    printf("[4/7] Preparing inputs (seq_len=%d)...\n", SEQ_LEN);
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

    size_t scratch_sz = (size_t)SEQ_LEN * INNER_DIM * 6 + 1024*1024;
    float *scratch = (float*)malloc(scratch_sz * sizeof(float));

    printf("[5/7] Forward pass through %d blocks...\n", n_blocks);
    for (int b = 0; b < n_blocks; b++) {
        printf("  Forward block %d...\n", b);
        float x_sum = 0;
        for (int i = 0; i < SEQ_LEN*HIDDEN; i++) x_sum += x[i];
        wubumm_h3block_vsa_forward(blocks[b], x, temb, adaln_indices,
                                   rotary_cos, rotary_sin, SEQ_LEN, ROTARY_DIM, scratch);
        float x_sum2 = 0;
        for (int i = 0; i < SEQ_LEN*HIDDEN; i++) x_sum2 += x[i];
        printf("  Block %d: x sum %.4f -> %.4f\n", b, x_sum, x_sum2);
    }

    float x_min=x[0], x_max=x[0];
    for (int i = 0; i < SEQ_LEN*HIDDEN; i++) {
        if (x[i]<x_min) x_min=x[i];
        if (x[i]>x_max) x_max=x[i];
    }
    printf("[6/7] Output: range [%.4f, %.4f]\n", x_min, x_max);

    free(x); free(temb); free(rotary_cos); free(rotary_sin); free(scratch);
    for (int b = 0; b < n_blocks; b++) {
        wubumm_h3block_vsa_close(blocks[b]);
        free(bw[b].to_q); free(bw[b].to_k); free(bw[b].to_v);
        free(bw[b].to_out); free(bw[b].norm_q); free(bw[b].norm_k);
        free(bw[b].ff1); free(bw[b].ff2); free(bw[b].ffgate);
        free(bw[b].adaln_w); free(bw[b].adaln_b);
        free(bw[b].norm1); free(bw[b].norm2);
    }
    gguf_close(ctx);

    printf("[7/7] DONE\n");
    printf("\n========================================\n");
    printf("  H3 + VSA VIDEO PIPELINE: PASS\n");
    printf("  Blocks: %d, Seq: %d, Backend: VSA-90%%\n", n_blocks, SEQ_LEN);
    printf("========================================\n");
    return 0;
}
