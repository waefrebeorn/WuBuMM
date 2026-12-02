/* Time the engine's own attention_full at take sizes. Include-the-TU so it is the shipped function.
 *
 * Why: the 480x832 take (5,078 tokens) had not finished 10 of 50 blocks after 87 minutes, while 216
 * tokens does 50 blocks in 83 s. That is ~13x worse than the token ratio predicts, so the cost is not
 * the GEMMs -- measure the attention instead of guessing.
 *
 *   cc -std=c11 -O2 -mavx2 -mfma -fopenmp -static -o build/bench_h3_attn.exe tools/bench_h3_attn.c \
 *      src/wubumm_h3block_q8.c src/wubumm_graph.c src/wubumm_revolver.c src/gemv_int8_fast.c \
 *      src/wubumm_h3_rope.c src/wubumm_h3_rope_tables.c src/wubumm_h3_convrot.c src/wubumm_h3_time.c -lm
 */
#define main engine_main_unused
#include "../src/wubumm_h3_engine.c"
#undef main

#include <time.h>

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    int HD = 128, heads = 56;
    if (argc > 2) heads = atoi(argv[2]);
    int IH = HD * heads;
    int sizes[8] = {216, 1024, 2048, 5078};
    if (argc > 1 && atoi(argv[1]) > 0) { sizes[0] = atoi(argv[1]); argc--; argv++; }
    int nsizes = 4;
    if (argc > 1) { nsizes = argc - 1; for (int i = 0; i < nsizes; i++) sizes[i] = atoi(argv[i + 1]); } else nsizes = 1;

    for (size_t si = 0; si < (size_t)nsizes; si++) {
        const int n = sizes[si];
        const size_t els = (size_t)n * IH;
        float *q = malloc(els * sizeof(float));
        float *k = malloc(els * sizeof(float));
        float *v = malloc(els * sizeof(float));
        float *o = malloc(els * sizeof(float));
        if (!q || !k || !v || !o) { printf("oom at n=%d\n", n); return 1; }
        for (size_t i = 0; i < els; i++) {
            q[i] = (float)((int)(i * 1103515245u % 2000) - 1000) / 1000.0f;
            k[i] = (float)((int)(i * 1664525u % 2000) - 1000) / 1000.0f;
            v[i] = (float)((int)(i * 22695477u % 2000) - 1000) / 1000.0f;
        }
        /* attention_full uses the engine's shared score scratch; the engine allocates it in main. */
        free(scores);
        scores = malloc((size_t)H3_QBLK * (size_t)n * sizeof(float));
        scores_cap = (size_t)H3_QBLK * (size_t)n;
        if (!scores) { printf("oom scores at n=%d\n", n); return 1; }
        double t0 = now_s();
        attention_full(q, k, v, o, n, IH, HD, heads, 1);
        double dt = now_s() - t0;
        /* 2 * n^2 * HD * heads flops: one dot and one weighted sum per (head, query, key) */
        double gflop = 2.0 * (double)n * (double)n * (double)HD * (double)heads / 1e9;
        double touch = 0;
        for (size_t i = 0; i < els; i += 4096) touch += o[i];
        printf("n=%5d  attention %8.2f s  (%6.2f GFLOP-s, %6.1f GFLOPS)  sum %8.3f\n", n, dt,
               gflop / dt, gflop / dt, touch);
        fflush(stdout);
        free(q); free(k); free(v); free(o);
    }
    return 0;
}
