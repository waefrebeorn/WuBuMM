/*
 * h3_mmap_pipeline.c — Ultra-fast pipeline using pre-cached F32 weights via mmap.
 *
 * Instead of loading int8 from safetensors and dequantizing, we mmap
 * pre-dequantized F32 weights from raw .bin files.
 *
 * Expected speedup: load 1500ms → 200ms (7.5× faster loading)
 * Combined with threaded overlap: total ~100 sec for 4 steps (3.5× vs original)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <sys/stat.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#endif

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

/* Mmap'd weight file */
typedef struct {
    float *data;
    size_t n_elements;
#ifdef _WIN32
    HANDLE hFile, hMap;
#else
    int fd;
    size_t file_size;
#endif
} MmapFile;

static int mmap_open(MmapFile *mf, const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) { fprintf(stderr, "stat failed: %s\n", path); return -1; }
    mf->n_elements = st.st_size / sizeof(float);
    mf->data = NULL;
#ifdef _WIN32
    mf->hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (mf->hFile == INVALID_HANDLE_VALUE) { fprintf(stderr, "CreateFile failed (%lu): %s\n", GetLastError(), path); return -1; }
    mf->hMap = CreateFileMapping(mf->hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!mf->hMap) { fprintf(stderr, "CreateFileMapping failed (%lu)\n", GetLastError()); CloseHandle(mf->hFile); return -1; }
    mf->data = (float*)MapViewOfFile(mf->hMap, FILE_MAP_READ, 0, 0, 0);
    if (!mf->data) { fprintf(stderr, "MapViewOfFile failed (%lu)\n", GetLastError()); CloseHandle(mf->hMap); CloseHandle(mf->hFile); return -1; }
#else
    mf->fd = open(path, O_RDONLY);
    if (mf->fd < 0) return -1;
    mf->file_size = st.st_size;
    mf->data = (float*)mmap(NULL, mf->file_size, PROT_READ, MAP_PRIVATE, mf->fd, 0);
    if (mf->data == MAP_FAILED) { close(mf->fd); return -1; }
#endif
    return 0;
}

static void mmap_close(MmapFile *mf) {
    if (!mf->data) return;
#ifdef _WIN32
    UnmapViewOfFile(mf->data);
    CloseHandle(mf->hMap);
    CloseHandle(mf->hFile);
#else
    munmap(mf->data, mf->file_size);
    close(mf->fd);
#endif
    mf->data = NULL;
}

/* Weight pointers from mmap'd files */
typedef struct {
    float *qkv, *out, *gate_compress, *fc1, *fc2;
} MmapWeights;

static const char *CACHE_DIR = "D:/1aivoice/WuBuMM/models/Kijai-H3/cached_f32";

static int load_block_mmap(int b, MmapWeights *w) {
    char path[1024];
    MmapFile mf;

    snprintf(path, sizeof(path), "%s/blocks_%d_attn_qkv_proj_weight.bin", CACHE_DIR, b);
    if (mmap_open(&mf, path) < 0) return -1;
    w->qkv = mf.data;  /* Don't close — keep mapped */

    snprintf(path, sizeof(path), "%s/blocks_%d_attn_out_proj_weight.bin", CACHE_DIR, b);
    if (mmap_open(&mf, path) < 0) return -1;
    w->out = mf.data;

    snprintf(path, sizeof(path), "%s/blocks_%d_attn_to_gate_compress_weight.bin", CACHE_DIR, b);
    if (mmap_open(&mf, path) < 0) return -1;
    w->gate_compress = mf.data;

    snprintf(path, sizeof(path), "%s/blocks_%d_mlp_fc1_weight.bin", CACHE_DIR, b);
    if (mmap_open(&mf, path) < 0) return -1;
    w->fc1 = mf.data;

    snprintf(path, sizeof(path), "%s/blocks_%d_mlp_fc2_weight.bin", CACHE_DIR, b);
    if (mmap_open(&mf, path) < 0) return -1;
    w->fc2 = mf.data;

    return 0;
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

/* Split fc1 [28672, 5376] into ff1 [14336, 5376] + ffgate [14336, 5376] */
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
    int total_blocks = 50;

    printf("=== MMAP PIPELINE ===\n");
    printf("Blocks: %d, Steps: %d\n\n", total_blocks, steps);

    double t_total = clock() / (double)CLOCKS_PER_SEC;

    for (int step = 0; step < steps; step++) {
        float sigma = sigmas[step];
        for (int i = 0; i < TEMB_DIM; i++)
            temb[i] = sinf(sigma * powf(10000.0f, -(float)i / TEMB_DIM));

        double t_step = clock() / (double)CLOCKS_PER_SEC;

        for (int b = 0; b < total_blocks; b++) {
            MmapWeights mw;
            if (load_block_mmap(b, &mw) < 0) {
                printf("Block %d: mmap fail\n", b);
                break;
            }

            float *to_q, *to_k, *to_v;
            split_qkv(mw.qkv, &to_q, &to_k, &to_v);

            float *ff1, *ffgate;
            split_fc1(mw.fc1, &ff1, &ffgate);

            /* Small weights (norms, adaln) — use zeros for now */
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
                to_q, to_k, to_v, mw.out,
                nq, nk, ff1, mw.fc2, ffgate,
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
    printf("\nTOTAL: %.2f sec\n", t_total_end - t_total);

    free(x); free(temb); free(rc); free(rs); free(scratch);
    return 0;
}
