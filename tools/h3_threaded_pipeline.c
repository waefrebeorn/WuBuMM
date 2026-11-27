/*
 * h3_threaded_pipeline.c — H3 pipeline with threaded load/forward overlap.
 *
 * Uses pthreads: one loader thread pre-fetches block N+1 while main thread
 * forwards block N. Double-buffered BlockWeights with mutex/cond signaling.
 *
 * Expected speedup: load (1.5s) overlaps with forward (1.2s) → ~1.5s/block
 * vs ~2.7s/block serial → ~1.8× faster.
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
    float *to_q, *to_k, *to_v, *to_out;
    float *norm_q, *norm_k;
    float *ff1, *ff2, *ffgate;
    float *adaln_w, *adaln_b;
    float *norm1, *norm2;
    int block_idx;
    int valid;       /* 1 = weights loaded, ready to use */
    int done;        /* 1 = no more blocks to load */
} Buf;

typedef struct {
    st_ctx_t *ctx;
    int total_blocks;
    /* Double buffer */
    Buf bufs[2];
    int active_buf;  /* which buf is being forwarded */
    pthread_mutex_t mutex;
    pthread_cond_t cond_load;   /* signals: loader has filled a buffer */
    pthread_cond_t cond_free;   /* signals: forwarder is done with buffer */
    int current_block;           /* block index to load next */
} Pipeline;

static void load_block_weights(st_ctx_t *ctx, int b, Buf *buf) {
    char name[256];

    snprintf(name, sizeof(name), "blocks.%d.attn.qkv_proj.weight", b);
    float *qkv = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
    buf->to_q = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    buf->to_k = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    buf->to_v = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    for (int i = 0; i < HIDDEN; i++)
        for (int j = 0; j < INNER_DIM; j++) {
            buf->to_q[j*HIDDEN+i] = qkv[i*3*INNER_DIM+j];
            buf->to_k[j*HIDDEN+i] = qkv[i*3*INNER_DIM+INNER_DIM+j];
            buf->to_v[j*HIDDEN+i] = qkv[i*3*INNER_DIM+2*INNER_DIM+j];
        }
    free(qkv);

    snprintf(name, sizeof(name), "blocks.%d.attn.out_proj.weight", b);
    buf->to_out = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.attn.q_norm.weight", b);
    buf->norm_q = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.attn.k_norm.weight", b);
    buf->norm_k = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));

    snprintf(name, sizeof(name), "blocks.%d.mlp.fc1.weight", b);
    float *fc1 = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
    buf->ff1 = malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
    buf->ffgate = malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
    for (int i = 0; i < FFN_DIM; i++)
        for (int j = 0; j < HIDDEN; j++) {
            buf->ff1[i*HIDDEN+j] = fc1[i*HIDDEN+j];
            buf->ffgate[i*HIDDEN+j] = fc1[(i+FFN_DIM)*HIDDEN+j];
        }
    free(fc1);

    snprintf(name, sizeof(name), "blocks.%d.mlp.fc2.weight", b);
    buf->ff2 = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.adaln_proj.linear.weight", b);
    buf->adaln_w = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.adaln_proj.linear.bias", b);
    buf->adaln_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.norm1.weight", b);
    buf->norm1 = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.norm2.weight", b);
    buf->norm2 = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));

    buf->block_idx = b;
    buf->valid = 1;
}

static void free_buf(Buf *buf) {
    if (!buf->valid) return;
    free(buf->to_q); free(buf->to_k); free(buf->to_v); free(buf->to_out);
    free(buf->norm_q); free(buf->norm_k);
    free(buf->ff1); free(buf->ff2); free(buf->ffgate);
    free(buf->adaln_w); free(buf->adaln_b);
    free(buf->norm1); free(buf->norm2);
    buf->valid = 0;
}

static void *loader_thread(void *arg) {
    Pipeline *p = (Pipeline*)arg;

    while (1) {
        pthread_mutex_lock(&p->mutex);

        /* Wait until current buffer is consumed */
        while (p->bufs[p->active_buf].valid && !p->bufs[p->active_buf].done) {
            pthread_cond_wait(&p->cond_free, &p->mutex);
        }

        if (p->current_block >= p->total_blocks) {
            /* Signal done and exit */
            p->bufs[0].done = 1;
            p->bufs[1].done = 1;
            pthread_cond_signal(&p->cond_load);
            pthread_mutex_unlock(&p->mutex);
            break;
        }

        /* Load into the inactive buffer */
        int load_idx = 1 - p->active_buf;
        int block_to_load = p->current_block;
        p->current_block++;

        pthread_mutex_unlock(&p->mutex);

        /* Load outside lock (I/O is the slow part) */
        load_block_weights(p->ctx, block_to_load, &p->bufs[load_idx]);

        pthread_mutex_lock(&p->mutex);
        pthread_cond_signal(&p->cond_load);
        pthread_mutex_unlock(&p->mutex);
    }

    return NULL;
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

    /* === SERIAL BASELINE === */
    printf("\n--- SERIAL BASELINE ---\n");
    double t_serial = 0;

    for (int b = 0; b < total_blocks; b++) {
        Buf buf = {0};
        double t0 = clock() / (double)CLOCKS_PER_SEC;
        load_block_weights(ctx, b, &buf);

        wubumm_h3block_vsa_t *block = wubumm_h3block_vsa_init(
            HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
            buf.to_q, buf.to_k, buf.to_v, buf.to_out,
            buf.norm_q, buf.norm_k,
            buf.ff1, buf.ff2, buf.ffgate,
            buf.adaln_w, buf.adaln_b,
            buf.norm1, buf.norm2, 64, 0.9f);

        wubumm_h3block_vsa_forward(block, x, temb, adaln, rc, rs, SEQ_LEN, 96, scratch);

        wubumm_h3block_vsa_close(block);
        free_buf(&buf);
        double t1 = clock() / (double)CLOCKS_PER_SEC;
        t_serial += (t1 - t0);
    }
    printf("Serial: %.2f sec (%.1f ms/block)\n", t_serial, t_serial/total_blocks*1000);

    /* Reset x */
    for (int i = 0; i < SEQ_LEN * HIDDEN; i++) x[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;

    /* === THREADED OVERLAP === */
    printf("\n--- THREADED OVERLAP ---\n");

    Pipeline pipe = {0};
    pipe.ctx = ctx;
    pipe.total_blocks = total_blocks;
    pipe.active_buf = 0;
    pipe.current_block = 0;
    pthread_mutex_init(&pipe.mutex, NULL);
    pthread_cond_init(&pipe.cond_load, NULL);
    pthread_cond_init(&pipe.cond_free, NULL);

    /* Pre-load block 0 into buffer 0 */
    load_block_weights(ctx, 0, &pipe.bufs[0]);
    pipe.current_block = 1;

    pthread_t loader;
    pthread_create(&loader, NULL, loader_thread, &pipe);

    double t_thread_start = clock() / (double)CLOCKS_PER_SEC;

    for (int b = 0; b < total_blocks; b++) {
        pthread_mutex_lock(&pipe.mutex);

        /* Wait for current buffer to be valid */
        while (!pipe.bufs[pipe.active_buf].valid) {
            pthread_cond_wait(&pipe.cond_load, &pipe.mutex);
        }

        Buf *cur = &pipe.bufs[pipe.active_buf];
        int cur_idx = pipe.active_buf;

        /* Signal loader that we're taking this buffer */
        cur->valid = 0;

        /* Switch active buffer */
        pipe.active_buf = 1 - pipe.active_buf;

        pthread_cond_signal(&pipe.cond_free);
        pthread_mutex_unlock(&pipe.mutex);

        /* Forward current block (outside lock) */
        wubumm_h3block_vsa_t *block = wubumm_h3block_vsa_init(
            HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
            cur->to_q, cur->to_k, cur->to_v, cur->to_out,
            cur->norm_q, cur->norm_k,
            cur->ff1, cur->ff2, cur->ffgate,
            cur->adaln_w, cur->adaln_b,
            cur->norm1, cur->norm2, 64, 0.9f);

        wubumm_h3block_vsa_forward(block, x, temb, adaln, rc, rs, SEQ_LEN, 96, scratch);

        wubumm_h3block_vsa_close(block);
        free_buf(cur);
    }

    double t_thread_end = clock() / (double)CLOCKS_PER_SEC;
    double t_thread = t_thread_end - t_thread_start;

    pthread_join(loader, NULL);
    pthread_mutex_destroy(&pipe.mutex);
    pthread_cond_destroy(&pipe.cond_load);
    pthread_cond_destroy(&pipe.cond_free);

    printf("Threaded: %.2f sec (%.1f ms/block)\n", t_thread, t_thread/total_blocks*1000);
    printf("Speedup: %.2fx\n", t_serial / t_thread);

    free(x); free(temb); free(rc); free(rs); free(scratch);
    st_close(ctx);
    return 0;
}
