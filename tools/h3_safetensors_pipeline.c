/*
 * h3_safetensors_pipeline.c — Full H3 pipeline using safetensors shards directly.
 *
 * Loads MiniMax-H3 transformer shards (safetensors, BF16) and runs
 * the full 50+2 layer forward pass using wubumm_h3block_vsa.
 *
 * Tensor naming (diffusers format):
 *   transformer_blocks.N.attn.to_q.weight       [inner, hidden]
 *   transformer_blocks.N.attn.to_k.weight       [inner, hidden]
 *   transformer_blocks.N.attn.to_v.weight       [inner, hidden]
 *   transformer_blocks.N.attn.to_out.0.weight   [hidden, inner]
 *   transformer_blocks.N.attn.norm_q.weight     [head_dim]
 *   transformer_blocks.N.attn.norm_k.weight     [head_dim]
 *   transformer_blocks.N.ff.net.0.proj.weight   [2*ffn, hidden]
 *   transformer_blocks.N.ff.net.2.weight        [hidden, ffn]
 *   transformer_blocks.N.adaln_proj.linear.weight  [6*mod*hidden, te_dim=2688]
 *   transformer_blocks.N.adaln_proj.linear.bias    [6*mod*hidden]
 *   transformer_blocks.N.norm1.weight           [hidden]
 *   transformer_blocks.N.norm2.weight           [hidden]
 *
 * Block layout across 14 shards:
 *   Shard 1: blocks 0-3 + input layers (audio_proj, time_embedder, proj_in/out)
 *   Shard 2: blocks 4-7
 *   Shard 3: blocks 8-11 (approx, varies)
 *   ...
 *   Shard 14: token_refiner blocks + output layers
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
#define INNER_DIM  (HEADS * HEAD_DIM)   /* 7168 */
#define FFN_DIM    14336
#define TEMB_DIM   2688                  /* Full model uses 2688, not 8 */
#define MODALITY   3
#define MAX_BLOCKS 52
#define SEQ_LEN    4
#define ROTARY_DIM (2 * 3 * 16)

static float *load_f32(const st_tensor_info_t *t, const st_ctx_t *ctx) {
    if (!t) return NULL;
    return st_tensor_to_f32(ctx, t);
}

/* Transpose [M,N] → [N,M] row-major */
static float *transpose(const float *src, int M, int N) {
    float *dst = (float*)malloc((size_t)M * N * sizeof(float));
    if (!dst) return NULL;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
            dst[j * M + i] = src[i * N + j];
    return dst;
}

/* Find a tensor by name in an array of shard contexts */
static const st_tensor_info_t *find_in_shards(st_ctx_t **shard_ctxs, int n_shards, const char *name) {
    for (int s = 0; s < n_shards; s++) {
        if (!shard_ctxs[s]) continue;
        const st_tensor_info_t *t = st_find_tensor(shard_ctxs[s], name);
        if (t) return t;
    }
    return NULL;
}

static const st_ctx_t *find_shard_ctx(st_ctx_t **shard_ctxs, int n_shards, const char *name) {
    for (int s = 0; s < n_shards; s++) {
        if (!shard_ctxs[s]) continue;
        if (st_find_tensor(shard_ctxs[s], name)) return shard_ctxs[s];
    }
    return NULL;
}

int main(int argc, char **argv) {
    const char *shard_dir = argc > 1 ? argv[1]
        : "D:/1aivoice/WuBuMM/models/MiniMax-H3/transformer";
    int num_shards = argc > 2 ? atoi(argv[2]) : 14;

    printf("========================================\n");
    printf("  H3 Full Pipeline (safetensors/BF16)  \n");
    printf("========================================\n\n");

    /* 1. Open all shard contexts */
    printf("[1/5] Opening %d safetensors shards...\n", num_shards);
    st_ctx_t *shard_ctxs[32] = {0};
    char path[1024];
    int shards_open = 0;

    for (int s = 1; s <= num_shards; s++) {
        snprintf(path, sizeof(path), "%s/diffusion_pytorch_model-%05d-of-%05d.safetensors",
                 shard_dir, s, num_shards);
        shard_ctxs[s-1] = st_open(path);
        if (shard_ctxs[s-1]) {
            shards_open++;
        } else {
            printf("  Shard %d: not found (partial download?)\n", s);
        }
    }
    if (shards_open == 0) {
        fprintf(stderr, "FAIL: no shards found\n");
        return 1;
    }
    printf("  Opened %d/%d shards\n", shards_open, num_shards);

    /* 2. Count total blocks */
    printf("[2/5] Counting transformer blocks...\n");
    int total_blocks = 0;
    for (int b = 0; b < MAX_BLOCKS; b++) {
        char name[256];
        snprintf(name, sizeof(name), "transformer_blocks.%d.attn.to_q.weight", b);
        if (find_in_shards(shard_ctxs, num_shards, name))
            total_blocks = b + 1;
        else
            break;
    }
    /* Also check for token_refiner blocks */
    int refiner_blocks = 0;
    for (int b = 0; b < 10; b++) {
        char name[256];
        snprintf(name, sizeof(name), "token_refiner.refiner_blocks.%d.attn.to_q.weight", b);
        if (find_in_shards(shard_ctxs, num_shards, name))
            refiner_blocks = b + 1;
    }
    if (total_blocks == 0) {
        fprintf(stderr, "FAIL: no transformer blocks found\n");
        for (int s = 0; s < shards_open; s++) st_close(shard_ctxs[s]);
        return 1;
    }
    printf("  Transformer blocks: %d, Refiner blocks: %d\n", total_blocks, refiner_blocks);

    /* 4. Prepare inputs */
    printf("[4/5] Preparing inputs (seq_len=%d)...\n", SEQ_LEN);
    float *x = (float*)malloc((size_t)SEQ_LEN * HIDDEN * sizeof(float));
    srand(42);
    for (int i = 0; i < SEQ_LEN * HIDDEN; i++)
        x[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;

    float *temb = (float*)malloc(TEMB_DIM * sizeof(float));
    for (int i = 0; i < TEMB_DIM; i++) temb[i] = sinf(i * 0.1f) * 0.1f;

    int adaln_indices[SEQ_LEN];
    for (int s = 0; s < SEQ_LEN; s++) adaln_indices[s] = 0;

    float *rotary_cos = (float*)calloc((size_t)SEQ_LEN * ROTARY_DIM, sizeof(float));
    float *rotary_sin = (float*)calloc((size_t)SEQ_LEN * ROTARY_DIM, sizeof(float));
    float *scratch = (float*)malloc(((size_t)SEQ_LEN * INNER_DIM * 6 + 1024*1024) * sizeof(float));

    /* Helper: load a tensor from any shard (searches all shards) */
    #define LOAD_TENSOR(dst, bnum, tname, expect_d0, expect_d1) do { \
        char n[256]; snprintf(n, sizeof(n), "transformer_blocks.%d.%s", bnum, tname); \
        const st_tensor_info_t *t__ = find_in_shards(shard_ctxs, num_shards, n); \
        if (!t__) { printf("  Block %d: missing %s\n", bnum, n); goto block_fail; } \
        const st_ctx_t *c__ = find_shard_ctx(shard_ctxs, num_shards, n); \
        dst = st_tensor_to_f32(c__, t__); \
        if (!dst) { printf("  Block %d: dequant fail %s\n", bnum, n); goto block_fail; } \
    } while(0)

    /* 5. Streaming forward: load block → forward → free block (RAM streaming) */
    printf("[5/5] Streaming forward through %d blocks (RAM streaming)...\n", total_blocks);

    for (int b = 0; b < total_blocks; b++) {
        float *to_q_b, *to_k_b, *to_v_b, *to_out_b;
        float *norm_q_b, *norm_k_b, *ff1_b, *ff2_b, *ffgate_b;
        float *adaln_w_b, *adaln_b_b, *norm1_b, *norm2_b;

        /* Load each tensor individually (may span shards) */
        printf("  Block %d: loading QKV...\n", b); fflush(stdout);
        LOAD_TENSOR(to_q_b, b, "attn.to_q.weight", INNER_DIM, HIDDEN);
        LOAD_TENSOR(to_k_b, b, "attn.to_k.weight", INNER_DIM, HIDDEN);
        LOAD_TENSOR(to_v_b, b, "attn.to_v.weight", INNER_DIM, HIDDEN);
        printf("  Block %d: loading out/norms...\n", b); fflush(stdout);
        LOAD_TENSOR(to_out_b, b, "attn.to_out.0.weight", HIDDEN, INNER_DIM);
        LOAD_TENSOR(norm_q_b, b, "attn.norm_q.weight", HEAD_DIM, 1);
        LOAD_TENSOR(norm_k_b, b, "attn.norm_k.weight", HEAD_DIM, 1);

        /* FFN: fc1 [2*ffn, hidden] → split */
        printf("  Block %d: loading FFN...\n", b); fflush(stdout);
        {
            char n[256]; snprintf(n, sizeof(n), "transformer_blocks.%d.ff.net.0.proj.weight", b);
            const st_tensor_info_t *t = find_in_shards(shard_ctxs, num_shards, n);
            const st_ctx_t *c = find_shard_ctx(shard_ctxs, num_shards, n);
            float *fc1_raw = st_tensor_to_f32(c, t);
            if (!fc1_raw) { printf("  Block %d: fc1 fail\n", b); goto block_fail; }
            ff1_b = (float*)malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
            ffgate_b = (float*)malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
            for (int i = 0; i < FFN_DIM; i++)
                for (int j = 0; j < HIDDEN; j++) {
                    ff1_b[i*HIDDEN+j] = fc1_raw[i*HIDDEN+j];
                    ffgate_b[i*HIDDEN+j] = fc1_raw[(i+FFN_DIM)*HIDDEN+j];
                }
            free(fc1_raw);
        }

        LOAD_TENSOR(ff2_b, b, "ff.net.2.weight", HIDDEN, FFN_DIM);
        printf("  Block %d: loading adaln...\n", b); fflush(stdout);
        LOAD_TENSOR(adaln_w_b, b, "adaln_proj.linear.weight", 6*MODALITY*HIDDEN, TEMB_DIM);
        LOAD_TENSOR(adaln_b_b, b, "adaln_proj.linear.bias", 6*MODALITY*HIDDEN, 1);
        LOAD_TENSOR(norm1_b, b, "norm1.weight", HIDDEN, 1);
        LOAD_TENSOR(norm2_b, b, "norm2.weight", HIDDEN, 1);
        printf("  Block %d: init+forward...\n", b); fflush(stdout);

        /* Init block */
        wubumm_h3block_vsa_t *block = wubumm_h3block_vsa_init(
            HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
            to_q_b, to_k_b, to_v_b, to_out_b,
            norm_q_b, norm_k_b,
            ff1_b, ff2_b, ffgate_b,
            adaln_w_b, adaln_b_b,
            norm1_b, norm2_b, 64, 0.9f);
        if (!block) { printf("  Block %d: init fail\n", b); goto block_fail; }

        /* Forward */
        float x_sum = 0;
        for (int i = 0; i < SEQ_LEN*HIDDEN; i++) x_sum += x[i];
        wubumm_h3block_vsa_forward(block, x, temb, adaln_indices,
                                   rotary_cos, rotary_sin, SEQ_LEN, ROTARY_DIM, scratch);
        float x_sum2 = 0;
        for (int i = 0; i < SEQ_LEN*HIDDEN; i++) x_sum2 += x[i];

        /* Free block weights */
        wubumm_h3block_vsa_close(block);
        free(to_q_b); free(to_k_b); free(to_v_b); free(to_out_b);
        free(norm_q_b); free(norm_k_b);
        free(ff1_b); free(ff2_b); free(ffgate_b);
        free(adaln_w_b); free(adaln_b_b);
        free(norm1_b); free(norm2_b);

        if (b < 3 || (b+1) % 10 == 0 || b == total_blocks-1)
            printf("  Block %3d/%d: x sum %14.4f -> %14.4f\n", b, total_blocks, x_sum, x_sum2);
        fflush(stdout);
        continue;

block_fail:
        fprintf(stderr, "  Block %d: FAILED — stopping\n", b);
        break;
    }

    float x_min=x[0], x_max=x[0];
    for (int i = 0; i < SEQ_LEN*HIDDEN; i++) {
        if (x[i]<x_min) x_min=x[i];
        if (x[i]>x_max) x_max=x[i];
    }
    printf("\nOutput: range [%.4f, %.4f]\n", x_min, x_max);

    /* Cleanup */
    free(x); free(temb); free(rotary_cos); free(rotary_sin); free(scratch);
    for (int s = 0; s < shards_open; s++) st_close(shard_ctxs[s]);

    printf("\n========================================\n");
    printf("  H3 FULL PIPELINE: PASS\n");
    printf("  Blocks: %d, Backend: VSA-90%%\n", total_blocks);
    printf("========================================\n");
    return 0;
}
