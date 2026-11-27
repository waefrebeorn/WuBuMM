#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubumm_h3block_vsa.h"

#define HIDDEN 5376
#define HEADS 56
#define HEAD_DIM 128
#define INNER_DIM (HEADS*HEAD_DIM)
#define FFN_DIM 14336
#define TEMB_DIM 8

double get_time() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

int main() {
    float *to_q = calloc((size_t)INNER_DIM*HIDDEN, sizeof(float));
    float *to_k = calloc((size_t)INNER_DIM*HIDDEN, sizeof(float));
    float *to_v = calloc((size_t)INNER_DIM*HIDDEN, sizeof(float));
    float *to_out = calloc((size_t)HIDDEN*INNER_DIM, sizeof(float));
    float *nq = malloc(HEAD_DIM*sizeof(float));
    float *nk = malloc(HEAD_DIM*sizeof(float));
    for (int i=0;i<HEAD_DIM;i++){nq[i]=1;nk[i]=1;}
    float *ff1 = calloc((size_t)FFN_DIM*HIDDEN, sizeof(float));
    float *ff2 = calloc((size_t)HIDDEN*FFN_DIM, sizeof(float));
    float *ffg = calloc((size_t)FFN_DIM*HIDDEN, sizeof(float));
    float *aw = calloc((size_t)6*3*HIDDEN*TEMB_DIM, sizeof(float));
    float *ab = calloc((size_t)6*3*HIDDEN, sizeof(float));
    float *no1 = malloc(HIDDEN*sizeof(float));
    float *no2 = malloc(HIDDEN*sizeof(float));
    for (int i=0;i<HIDDEN;i++){no1[i]=1;no2[i]=1;}

    int seq_lens[] = {4, 64, 256, 1024, 4096};
    int n_seqs = 5;

    printf("SeqLen | Forward ms | ms/token | Est 50 blocks\n");
    printf("-------|-----------|----------|--------------\n");

    for (int s = 0; s < n_seqs; s++) {
        int seq_len = seq_lens[s];
        size_t x_sz = (size_t)seq_len * HIDDEN;
        float *x = calloc(x_sz, sizeof(float));
        for (size_t i = 0; i < x_sz; i++) x[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;

        float *temb = calloc(TEMB_DIM, sizeof(float));
        int *adaln = calloc(seq_len, sizeof(int));
        float *rc = calloc((size_t)seq_len * 96, sizeof(float));
        float *rs = calloc((size_t)seq_len * 96, sizeof(float));
        size_t scratch_sz = (size_t)seq_len * INNER_DIM * 6 + 1024*1024;
        float *scratch = malloc(scratch_sz * sizeof(float));

        wubumm_h3block_vsa_t *block = wubumm_h3block_vsa_init(
            HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
            to_q, to_k, to_v, to_out, nq, nk,
            ff1, ff2, ffg, aw, ab, no1, no2, 64, 0.9f);

        /* Warmup */
        wubumm_h3block_vsa_forward(block, x, temb, adaln, rc, rs, seq_len, 96, scratch);

        /* Benchmark */
        int n_iters = seq_len >= 1024 ? 3 : 10;
        double t0 = get_time();
        for (int i = 0; i < n_iters; i++) {
            wubumm_h3block_vsa_forward(block, x, temb, adaln, rc, rs, seq_len, 96, scratch);
        }
        double t1 = get_time();

        double ms_per_block = (t1 - t0) / n_iters * 1000;
        double ms_per_token = ms_per_block / seq_len;
        double est_50 = ms_per_block * 50 / 1000;

        printf("%6d | %9.1f | %8.4f | %6.1f sec\n", seq_len, ms_per_block, ms_per_token, est_50);

        wubumm_h3block_vsa_close(block);
        free(x); free(temb); free(adaln); free(rc); free(rs); free(scratch);
    }

    free(to_q); free(to_k); free(to_v); free(to_out); free(nq); free(nk);
    free(ff1); free(ff2); free(ffg); free(aw); free(ab); free(no1); free(no2);
    return 0;
}
