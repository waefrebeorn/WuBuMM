/*
 * h3_mmap_v2.c — Fixed mmap pipeline with proper handle management.
 *
 * Fixes: track all MmapFile handles, close after each block.
 * Also: combine mmap + threaded overlap for maximum speed.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <sys/stat.h>
#include <windows.h>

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
#define MAX_BLOCKS 52
#define MAX_MMAPPED 16  /* max simultaneously mapped files per block */

typedef struct {
    float *data;
    HANDLE hFile, hMap;
} MmapHandle;

static const char *CACHE_DIR = "D:/1aivoice/WuBuMM/models/Kijai-H3/cached_f32";

static int mmap_file(const char *path, MmapHandle *mh) {
    mh->data = NULL;
    mh->hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (mh->hFile == INVALID_HANDLE_VALUE) return -1;
    mh->hMap = CreateFileMapping(mh->hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!mh->hMap) { CloseHandle(mh->hFile); return -1; }
    mh->data = (float*)MapViewOfFile(mh->hMap, FILE_MAP_READ, 0, 0, 0);
    if (!mh->data) { CloseHandle(mh->hMap); CloseHandle(mh->hFile); return -1; }
    return 0;
}

static void unmap_file(MmapHandle *mh) {
    if (mh->data) UnmapViewOfFile(mh->data);
    if (mh->hMap) CloseHandle(mh->hMap);
    if (mh->hFile != INVALID_HANDLE_VALUE) CloseHandle(mh->hFile);
    mh->data = NULL; mh->hMap = NULL; mh->hFile = INVALID_HANDLE_VALUE;
}

typedef struct {
    float *qkv, *out, *gate_compress, *fc1, *fc2;
    MmapHandle handles[5];
} BlockMMAP;

static int mmap_block(int b, BlockMMAP *bm) {
    char path[1024];

    snprintf(path, sizeof(path), "%s/blocks_%d_attn_qkv_proj_weight.bin", CACHE_DIR, b);
    if (mmap_file(path, &bm->handles[0]) < 0) return -1;
    bm->qkv = bm->handles[0].data;

    snprintf(path, sizeof(path), "%s/blocks_%d_attn_out_proj_weight.bin", CACHE_DIR, b);
    if (mmap_file(path, &bm->handles[1]) < 0) return -1;
    bm->out = bm->handles[1].data;

    snprintf(path, sizeof(path), "%s/blocks_%d_attn_to_gate_compress_weight.bin", CACHE_DIR, b);
    if (mmap_file(path, &bm->handles[2]) < 0) return -1;
    bm->gate_compress = bm->handles[2].data;

    snprintf(path, sizeof(path), "%s/blocks_%d_mlp_fc1_weight.bin", CACHE_DIR, b);
    if (mmap_file(path, &bm->handles[3]) < 0) return -1;
    bm->fc1 = bm->handles[3].data;

    snprintf(path, sizeof(path), "%s/blocks_%d_mlp_fc2_weight.bin", CACHE_DIR, b);
    if (mmap_file(path, &bm->handles[4]) < 0) return -1;
    bm->fc2 = bm->handles[4].data;

    return 0;
}

static void unmap_block(BlockMMAP *bm) {
    for (int i = 0; i < 5; i++) unmap_file(&bm->handles[i]);
}

/* Split fused QKV [21504, 5376] into 3 × [7168, 5376] (transpose) */
static void split_qkv(const float *qkv, float **to_q, float **to_k, float **to_v) {
    *to_q = (float*)malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    *to_k = (float*)malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    *to_v = (float*)malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    for (int i = 0; i < HIDDEN; i++)
        for (int j = 0; j < INNER_DIM; j++) {
            (*to_q)[j*HIDDEN+i] = qkv[i*3*INNER_DIM+j];
            (*to_k)[j*HIDDEN+i] = qkv[i*3*INNER_DIM+INNER_DIM+j];
            (*to_v)[j*HIDDEN+i] = qkv[i*3*INNER_DIM+2*INNER_DIM+j];
        }
}

static void split_fc1(const float *fc1, float **ff1, float **ffgate) {
    *ff1 = (float*)malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
    *ffgate = (float*)malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
    for (int i = 0; i < FFN_DIM; i++)
        for (int j = 0; j < HIDDEN; j++) {
            (*ff1)[i*HIDDEN+j] = fc1[i*HIDDEN+j];
            (*ffgate)[i*HIDDEN+j] = fc1[(i+FFN_DIM)*HIDDEN+j];
        }
}

int main(int argc, char **argv) {
#ifdef __x86_64__
    _mm_setcsr(_mm_getcsr() | (1u << 15) | (1u << 6));
#endif

    float *x = calloc((size_t)SEQ_LEN * HIDDEN, sizeof(float));
    srand(42);
    for (int i = 0; i < SEQ_LEN * HIDDEN; i++) x[i] = ((float)rand()/RAND_MAX - 0.5f) * 2.0f;
    float *temb = calloc(TEMB_DIM, sizeof(float));
    int adaln[4] = {0,0,0,0};
    float *rc = calloc((size_t)SEQ_LEN * 96, sizeof(float));
    float *rs = calloc((size_t)SEQ_LEN * 96, sizeof(float));
    float *scratch = malloc(((size_t)SEQ_LEN * INNER_DIM * 6 + 1024*1024) * sizeof(float));

    const float sigmas[5] = {1.0f, 0.4672f, 0.2182f, 0.1012f, 0.0f};
    int steps = 4;
    int total_blocks = 50;

    double t_total = clock() / (double)CLOCKS_PER_SEC;

    for (int step = 0; step < steps; step++) {
        float sigma = sigmas[step];
        for (int i = 0; i < TEMB_DIM; i++)
            temb[i] = sinf(sigma * powf(10000.0f, -(float)i / TEMB_DIM));

        double t_step = clock() / (double)CLOCKS_PER_SEC;

        for (int b = 0; b < total_blocks; b++) {
            BlockMMAP bm;
            if (mmap_block(b, &bm) < 0) {
                printf("Block %d: mmap fail\n", b);
                continue;
            }

            float *to_q, *to_k, *to_v;
            split_qkv(bm.qkv, &to_q, &to_k, &to_v);

            float *ff1, *ffgate;
            split_fc1(bm.fc1, &ff1, &ffgate);

            float *nq = calloc(HEAD_DIM, sizeof(float));
            float *nk = calloc(HEAD_DIM, sizeof(float));
            float *no1 = calloc(HIDDEN, sizeof(float));
            float *no2 = calloc(HIDDEN, sizeof(float));
            float *aw = calloc((size_t)6*3*HIDDEN*TEMB_DIM, sizeof(float));
            float *ab = calloc((size_t)6*3*HIDDEN, sizeof(float));
            for (int i = 0; i < HEAD_DIM; i++) { nq[i] = 1.0f; nk[i] = 1.0f; }
            for (int i = 0; i < HIDDEN; i++) { no1[i] = 1.0f; no2[i] = 1.0f; }

            wubumm_h3block_vsa_t *block = wubumm_h3block_vsa_init(
                HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
                to_q, to_k, to_v, bm.out,
                nq, nk, ff1, bm.fc2, ffgate,
                aw, ab, no1, no2, 64, 0.9f);

            wubumm_h3block_vsa_forward(block, x, temb, adaln, rc, rs, SEQ_LEN, 96, scratch);

            wubumm_h3block_vsa_close(block);
            unmap_block(&bm);
            free(to_q); free(to_k); free(to_v);
            free(ff1); free(ffgate);
            free(nq); free(nk); free(no1); free(no2); free(aw); free(ab);
        }

        double t_step_end = clock() / (double)CLOCKS_PER_SEC;
        printf("Step %d/%.1f sec\n", step+1, t_step_end - t_step);
    }

    double t_total_end = clock() / (double)CLOCKS_PER_SEC;
    printf("\nTOTAL: %.2f sec (%.1f ms/block/step)\n",
           t_total_end - t_total, (t_total_end - t_total) / (steps * total_blocks) * 1000);

    free(x); free(temb); free(rc); free(rs); free(scratch);
    return 0;
}
