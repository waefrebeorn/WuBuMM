/*
 * h3_mmap_v3.c — Mmap all weights once, reuse across all steps.
 *
 * Strategy:
 * 1. At startup, mmap all 250 weight files (5 per block × 50 blocks)
 * 2. Keep all mappings open (the OS caches them in RAM)
 * 3. For each step, just split QKV/fc1 and forward (no I/O!)
 *
 * Expected: step time = pure compute time (~12 sec for 50 blocks)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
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
#define MAX_BLOCKS 50

static const char *CACHE_DIR = "D:/1aivoice/WuBuMM/models/Kijai-H3/cached_f32";

typedef struct {
    float *qkv, *out, *gate_compress, *fc1, *fc2;
} BlockWeights;

static BlockWeights blocks[MAX_BLOCKS];
static int total_blocks = 0;

static int mmap_all(void) {
    for (int b = 0; b < MAX_BLOCKS; b++) {
        char path[1024];
        HANDLE hFile, hMap;
        float *data;

        /* QKV */
        snprintf(path, sizeof(path), "%s/blocks_%d_attn_qkv_proj_weight.bin", CACHE_DIR, b);
        hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (hFile == INVALID_HANDLE_VALUE) { total_blocks = b; return 0; }
        hMap = CreateFileMapping(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
        data = (float*)MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        blocks[b].qkv = data;
        CloseHandle(hMap);
        CloseHandle(hFile);

        /* out_proj */
        snprintf(path, sizeof(path), "%s/blocks_%d_attn_out_proj_weight.bin", CACHE_DIR, b);
        hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        hMap = CreateFileMapping(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
        blocks[b].out = (float*)MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(hMap);
        CloseHandle(hFile);

        /* gate_compress */
        snprintf(path, sizeof(path), "%s/blocks_%d_attn_to_gate_compress_weight.bin", CACHE_DIR, b);
        hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        hMap = CreateFileMapping(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
        blocks[b].gate_compress = (float*)MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(hMap);
        CloseHandle(hFile);

        /* fc1 */
        snprintf(path, sizeof(path), "%s/blocks_%d_mlp_fc1_weight.bin", CACHE_DIR, b);
        hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        hMap = CreateFileMapping(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
        blocks[b].fc1 = (float*)MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(hMap);
        CloseHandle(hFile);

        /* fc2 */
        snprintf(path, sizeof(path), "%s/blocks_%d_mlp_fc2_weight.bin", CACHE_DIR, b);
        hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        hMap = CreateFileMapping(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
        blocks[b].fc2 = (float*)MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(hMap);
        CloseHandle(hFile);
    }
    total_blocks = MAX_BLOCKS;
    return 0;
}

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

    printf("=== MMAP V3 (all weights cached) ===\n");

    double t0 = clock() / (double)CLOCKS_PER_SEC;
    mmap_all();
    double t1 = clock() / (double)CLOCKS_PER_SEC;
    printf("Blocks: %d, mmap time: %.2f sec\n", total_blocks, t1 - t0);

    /* Inputs */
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

    double t_total = clock() / (double)CLOCKS_PER_SEC;

    for (int step = 0; step < steps; step++) {
        float sigma = sigmas[step];
        for (int i = 0; i < TEMB_DIM; i++)
            temb[i] = sinf(sigma * powf(10000.0f, -(float)i / TEMB_DIM));

        double t_step = clock() / (double)CLOCKS_PER_SEC;

        for (int b = 0; b < total_blocks; b++) {
            float *to_q, *to_k, *to_v;
            split_qkv(blocks[b].qkv, &to_q, &to_k, &to_v);

            float *ff1, *ffgate;
            split_fc1(blocks[b].fc1, &ff1, &ffgate);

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
                to_q, to_k, to_v, blocks[b].out,
                nq, nk, ff1, blocks[b].fc2, ffgate,
                aw, ab, no1, no2, 64, 0.9f);

            wubumm_h3block_vsa_forward(block, x, temb, adaln, rc, rs, SEQ_LEN, 96, scratch);

            wubumm_h3block_vsa_close(block);
            free(to_q); free(to_k); free(to_v);
            free(ff1); free(ffgate);
            free(nq); free(nk); free(no1); free(no2); free(aw); free(ab);
        }

        double t_step_end = clock() / (double)CLOCKS_PER_SEC;
        printf("Step %d: %.2f sec\n", step+1, t_step_end - t_step);
    }

    double t_total_end = clock() / (double)CLOCKS_PER_SEC;
    printf("\nTOTAL: %.2f sec (%.1f ms/block/step)\n",
           t_total_end - t_total, (t_total_end - t_total) / (steps * total_blocks) * 1000);

    free(x); free(temb); free(rc); free(rs); free(scratch);
    return 0;
}
