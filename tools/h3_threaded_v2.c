/*
 * h3_threaded_v2.c — Simpler threaded overlap: load next while forwarding current.
 *
 * Pattern:
 *   Load block 0
 *   For each block N:
 *     Start thread to load block N+1
 *     Forward block N
 *     Join thread
 *     Swap buffers
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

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
    /* Weight pointers (caller-owned) */
    float *to_q, *to_k, *to_v, *to_out;
    float *norm_q, *norm_k;
    float *ff1, *ff2, *ffgate;
    float *adaln_w, *adaln_b;
    float *norm1, *norm2;
} Weights;

static st_ctx_t *g_ctx;
static int g_total_blocks;

static void load_block(st_ctx_t *ctx, int b, Weights *w) {
    char name[256];

    snprintf(name, sizeof(name), "blocks.%d.attn.qkv_proj.weight", b);
    float *qkv = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
    w->to_q = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    w->to_k = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    w->to_v = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    for (int i = 0; i < HIDDEN; i++)
        for (int j = 0; j < INNER_DIM; j++) {
            w->to_q[j*HIDDEN+i] = qkv[i*3*INNER_DIM+j];
            w->to_k[j*HIDDEN+i] = qkv[i*3*INNER_DIM+INNER_DIM+j];
            w->to_v[j*HIDDEN+i] = qkv[i*3*INNER_DIM+2*INNER_DIM+j];
        }
    free(qkv);

    snprintf(name, sizeof(name), "blocks.%d.attn.out_proj.weight", b);
    w->to_out = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.attn.q_norm.weight", b);
    w->norm_q = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.attn.k_norm.weight", b);
    w->norm_k = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));

    snprintf(name, sizeof(name), "blocks.%d.mlp.fc1.weight", b);
    float *fc1 = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
    w->ff1 = malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
    w->ffgate = malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
    for (int i = 0; i < FFN_DIM; i++)
        for (int j = 0; j < HIDDEN; j++) {
            w->ff1[i*HIDDEN+j] = fc1[i*HIDDEN+j];
            w->ffgate[i*HIDDEN+j] = fc1[(i+FFN_DIM)*HIDDEN+j];
        }
    free(fc1);

    snprintf(name, sizeof(name), "blocks.%d.mlp.fc2.weight", b);
    w->ff2 = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.adaln_proj.linear.weight", b);
    w->adaln_w = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.adaln_proj.linear.bias", b);
    w->adaln_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.norm1.weight", b);
    w->norm1 = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.norm2.weight", b);
    w->norm2 = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
}

static void free_weights(Weights *w) {
    free(w->to_q); free(w->to_k); free(w->to_v); free(w->to_out);
    free(w->norm_q); free(w->norm_k);
    free(w->ff1); free(w->ff2); free(w->ffgate);
    free(w->adaln_w); free(w->adaln_b);
    free(w->norm1); free(w->norm2);
}

/* Thread arg */
typedef struct {
    int block_idx;
    Weights *w;
    int done;
} LoadArg;

static void *load_thread(void *arg) {
    LoadArg *la = (LoadArg*)arg;
    if (la->block_idx < g_total_blocks) {
        load_block(g_ctx, la->block_idx, la->w);
    }
    la->done = 1;
    return NULL;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1]
        : "D:/1aivoice/WuBuMM/models/Kijai-H3/minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors";

#ifdef __x86_64__
    _mm_setcsr(_mm_getcsr() | (1u << 15) | (1u << 6));
#endif

    g_ctx = st_open(path);
    if (!g_ctx) { printf("FAIL open\n"); return 1; }

    g_total_blocks = 0;
    for (int b = 0; b < 52; b++) {
        char name[256];
        snprintf(name, sizeof(name), "blocks.%d.attn.qkv_proj.weight", b);
        if (st_find_tensor(g_ctx, name)) g_total_blocks = b + 1;
        else break;
    }
    printf("Blocks: %d\n", g_total_blocks);

    /* Inputs */
    float *x = calloc((size_t)SEQ_LEN * HIDDEN, sizeof(float));
    srand(42);
    for (int i = 0; i < SEQ_LEN * HIDDEN; i++) x[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;
    float *temb = calloc(TEMB_DIM, sizeof(float));
    int adaln[4] = {0,0,0,0};
    float *rc = calloc((size_t)SEQ_LEN * 96, sizeof(float));
    float *rs = calloc((size_t)SEQ_LEN * 96, sizeof(float));
    float *scratch = malloc(((size_t)SEQ_LEN * INNER_DIM * 6 + 1024*1024) * sizeof(float));

    /* === SERIAL BASELINE === */
    printf("\n--- SERIAL ---\n");
    double t_s = clock() / (double)CLOCKS_PER_SEC;

    for (int b = 0; b < g_total_blocks; b++) {
        Weights w;
        load_block(g_ctx, b, &w);

        wubumm_h3block_vsa_t *block = wubumm_h3block_vsa_init(
            HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
            w.to_q, w.to_k, w.to_v, w.to_out,
            w.norm_q, w.norm_k,
            w.ff1, w.ff2, w.ffgate,
            w.adaln_w, w.adaln_b,
            w.norm1, w.norm2, 64, 0.9f);

        wubumm_h3block_vsa_forward(block, x, temb, adaln, rc, rs, SEQ_LEN, 96, scratch);
        wubumm_h3block_vsa_close(block);
        free_weights(&w);
    }

    double t_s_end = clock() / (double)CLOCKS_PER_SEC;
    double serial_time = t_s_end - t_s;
    printf("Serial: %.2f sec (%.0f ms/block)\n", serial_time, serial_time/g_total_blocks*1000);

    /* Reset x */
    srand(42);
    for (int i = 0; i < SEQ_LEN * HIDDEN; i++) x[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;

    /* === THREADED OVERLAP === */
    printf("\n--- THREADED ---\n");
    double t_t = clock() / (double)CLOCKS_PER_SEC;

    /* Load block 0 */
    Weights w_curr;
    load_block(g_ctx, 0, &w_curr);

    for (int b = 0; b < g_total_blocks; b++) {
        Weights w_next = {0};
        LoadArg la = {.block_idx = b + 1, .w = &w_next, .done = 0};
        pthread_t loader;
        int has_next = (b + 1 < g_total_blocks);

        /* Start loading next block in background */
        if (has_next) {
            pthread_create(&loader, NULL, load_thread, &la);
        }

        /* Forward current block */
        wubumm_h3block_vsa_t *block = wubumm_h3block_vsa_init(
            HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
            w_curr.to_q, w_curr.to_k, w_curr.to_v, w_curr.to_out,
            w_curr.norm_q, w_curr.norm_k,
            w_curr.ff1, w_curr.ff2, w_curr.ffgate,
            w_curr.adaln_w, w_curr.adaln_b,
            w_curr.norm1, w_curr.norm2, 64, 0.9f);

        wubumm_h3block_vsa_forward(block, x, temb, adaln, rc, rs, SEQ_LEN, 96, scratch);
        wubumm_h3block_vsa_close(block);

        /* Wait for loader to finish */
        if (has_next) {
            pthread_join(loader, NULL);
        }

        /* Free previous weights, then swap */
        free_weights(&w_curr);
        w_curr = w_next;
    }
    /* Don't free w_curr again — already freed in last iteration */

    double t_t_end = clock() / (double)CLOCKS_PER_SEC;
    double thread_time = t_t_end - t_t;
    printf("Threaded: %.2f sec (%.0f ms/block)\n", thread_time, thread_time/g_total_blocks*1000);
    printf("Speedup: %.2fx\n", serial_time / thread_time);

    free(x); free(temb); free(rc); free(rs); free(scratch);
    st_close(g_ctx);
    return 0;
}
