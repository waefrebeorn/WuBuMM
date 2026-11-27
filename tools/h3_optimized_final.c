/*
 * h3_optimized_final.c — Final optimized pipeline: threaded + cached F32 + reweight.
 *
 * Combines all optimizations:
 * 1. Pre-cached F32 weights (no int8 dequant)
 * 2. Threaded load/forward overlap (1.62×)
 * 3. Block reweight (no init/close per block)
 * 4. FTZ+DAZ
 * 5. Reusable split buffers (no per-block malloc)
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

#include "wubumm_h3block_vsa.h"

#define HIDDEN     5376
#define HEADS      56
#define HEAD_DIM   128
#define INNER_DIM  (HEADS * HEAD_DIM)
#define FFN_DIM    14336
#define TEMB_DIM   8
#define SEQ_LEN    4
#define MAX_BLOCKS 50

static const char *CACHE_DIR = "D:/1aivoice/WuBuMM/models/Kijai-H3/cached_f32";

/* Reusable buffers */
static float *qkv_buf, *out_buf, *fc1_buf, *fc2_buf;
static float *to_q, *to_k, *to_v, *ff1, *ffg;

static void init_buffers(void) {
    qkv_buf = malloc((size_t)21504 * HIDDEN * sizeof(float));
    out_buf = malloc((size_t)HIDDEN * INNER_DIM * sizeof(float));
    fc1_buf = malloc((size_t)28672 * HIDDEN * sizeof(float));
    fc2_buf = malloc((size_t)HIDDEN * FFN_DIM * sizeof(float));
    to_q = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    to_k = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    to_v = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    ff1 = malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
    ffg = malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
}

static int load_block(int b) {
    char path[1024];
    FILE *f;

    snprintf(path, sizeof(path), "%s/blocks_%d_attn_qkv_proj_weight.bin", CACHE_DIR, b);
    f = fopen(path, "rb"); if (!f) return -1;
    fread(qkv_buf, sizeof(float), (size_t)21504 * HIDDEN, f); fclose(f);

    snprintf(path, sizeof(path), "%s/blocks_%d_attn_out_proj_weight.bin", CACHE_DIR, b);
    f = fopen(path, "rb"); if (!f) return -1;
    fread(out_buf, sizeof(float), (size_t)HIDDEN * INNER_DIM, f); fclose(f);

    snprintf(path, sizeof(path), "%s/blocks_%d_mlp_fc1_weight.bin", CACHE_DIR, b);
    f = fopen(path, "rb"); if (!f) return -1;
    fread(fc1_buf, sizeof(float), (size_t)28672 * HIDDEN, f); fclose(f);

    snprintf(path, sizeof(path), "%s/blocks_%d_mlp_fc2_weight.bin", CACHE_DIR, b);
    f = fopen(path, "rb"); if (!f) return -1;
    fread(fc2_buf, sizeof(float), (size_t)HIDDEN * FFN_DIM, f); fclose(f);

    /* Split QKV */
    for (int i = 0; i < HIDDEN; i++)
        for (int j = 0; j < INNER_DIM; j++) {
            to_q[j*HIDDEN+i] = qkv_buf[i*3*INNER_DIM+j];
            to_k[j*HIDDEN+i] = qkv_buf[i*3*INNER_DIM+INNER_DIM+j];
            to_v[j*HIDDEN+i] = qkv_buf[i*3*INNER_DIM+2*INNER_DIM+j];
        }

    /* Split fc1 */
    for (int i = 0; i < FFN_DIM; i++)
        for (int j = 0; j < HIDDEN; j++) {
            ff1[i*HIDDEN+j] = fc1_buf[i*HIDDEN+j];
            ffg[i*HIDDEN+j] = fc1_buf[(i+FFN_DIM)*HIDDEN+j];
        }

    return 0;
}

typedef struct {
    int block_idx;
    volatile int done;
} LoadArg;

static void *load_thread(void *arg) {
    LoadArg *la = (LoadArg*)arg;
    if (la->block_idx < MAX_BLOCKS)
        load_block(la->block_idx);
    la->done = 1;
    return NULL;
}

int main(int argc, char **argv) {
#ifdef __x86_64__
    _mm_setcsr(_mm_getcsr() | (1u << 15) | (1u << 6));
#endif

    init_buffers();

    float *x = calloc((size_t)SEQ_LEN * HIDDEN, sizeof(float));
    srand(42);
    for (int i = 0; i < SEQ_LEN * HIDDEN; i++) x[i] = ((float)rand()/RAND_MAX - 0.5f) * 2.0f;
    float *temb = calloc(TEMB_DIM, sizeof(float));
    int adaln[4] = {0,0,0,0};
    float *rc = calloc((size_t)SEQ_LEN * 96, sizeof(float));
    float *rs = calloc((size_t)SEQ_LEN * 96, sizeof(float));
    float *scratch = malloc(((size_t)SEQ_LEN * INNER_DIM * 6 + 1024*1024) * sizeof(float));

    /* Small weights */
    float *nq = malloc(HEAD_DIM * sizeof(float));
    float *nk = malloc(HEAD_DIM * sizeof(float));
    float *no1 = malloc(HIDDEN * sizeof(float));
    float *no2 = malloc(HIDDEN * sizeof(float));
    float *aw = malloc((size_t)6*3*HIDDEN*TEMB_DIM * sizeof(float));
    float *ab = malloc((size_t)6*3*HIDDEN * sizeof(float));
    for (int i = 0; i < HEAD_DIM; i++) { nq[i] = 1.0f; nk[i] = 1.0f; }
    for (int i = 0; i < HIDDEN; i++) { no1[i] = 1.0f; no2[i] = 1.0f; }

    const float sigmas[5] = {1.0f, 0.4672f, 0.2182f, 0.1012f, 0.0f};
    int steps = 4;
    int total_blocks = 50;

    printf("=== OPTIMIZED FINAL (threaded + cached F32 + reweight) ===\n");

    double t_total = clock() / (double)CLOCKS_PER_SEC;

    for (int step = 0; step < steps; step++) {
        float sigma = sigmas[step];
        for (int i = 0; i < TEMB_DIM; i++)
            temb[i] = sinf(sigma * powf(10000.0f, -(float)i / TEMB_DIM));

        double t_step = clock() / (double)CLOCKS_PER_SEC;

        /* Load block 0 */
        load_block(0);

        /* Create persistent block */
        wubumm_h3block_vsa_t *block = wubumm_h3block_vsa_init(
            HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
            to_q, to_k, to_v, out_buf, nq, nk,
            ff1, fc2_buf, ffg, aw, ab, no1, no2, 64, 0.9f);

        for (int b = 0; b < total_blocks; b++) {
            LoadArg la = {.block_idx = b + 1, .done = 0};
            pthread_t loader;
            int has_next = (b + 1 < total_blocks);

            /* Start loading next block */
            if (has_next) pthread_create(&loader, NULL, load_thread, &la);

            /* Forward current block */
            wubumm_h3block_vsa_forward(block, x, temb, adaln, rc, rs, SEQ_LEN, 96, scratch);

            /* Wait for loader */
            if (has_next) pthread_join(loader, NULL);

            /* Rewire to next weights */
            if (has_next) {
                wubumm_h3block_vsa_reweight(block,
                    to_q, to_k, to_v, out_buf,
                    nq, nk, ff1, fc2_buf, ffg,
                    aw, ab, no1, no2);
            }
        }

        wubumm_h3block_vsa_close(block);

        double t_step_end = clock() / (double)CLOCKS_PER_SEC;
        printf("Step %d: %.2f sec\n", step+1, t_step_end - t_step);
    }

    double t_total_end = clock() / (double)CLOCKS_PER_SEC;
    printf("\nTOTAL: %.2f sec (%.1f ms/block/step)\n",
           t_total_end - t_total, (t_total_end - t_total) / (steps * total_blocks) * 1000);

    free(x); free(temb); free(rc); free(rs); free(scratch);
    free(nq); free(nk); free(no1); free(no2); free(aw); free(ab);
    free(qkv_buf); free(out_buf); free(fc1_buf); free(fc2_buf);
    free(to_q); free(to_k); free(to_v); free(ff1); free(ffg);
    return 0;
}
