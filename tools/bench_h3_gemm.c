/* bench_h3_gemm — how long one H3 DiT block actually takes on this CPU.
 *
 * The engine's per-forward cost is dominated by seven int8 x f32 GEMMs per block:
 *
 *   q, k, v   [IH=7168, H=5376]     x N tokens
 *   out       [H=5376, IH=7168]
 *   ffg, ff1  [FD=14336, H=5376]
 *   ff2       [H=5376, FD=14336]
 *
 * which is 385 M int8 weights per block, 50 blocks. Multiplying by the token count of a real take
 * gives the only number that decides whether a CPU path is viable at all. This bench measures the
 * GEMMs themselves (gemm_int8_f32_batched), for several N, and prints:
 *   - tokens/s for one full block
 *   - projected seconds per DiT forward and per take at a given step count
 *
 * Build twice to compare threading:
 *   cc -std=c11 -O2 -mavx2 -mfma tools/bench_h3_gemm.c src/gemv_int8_fast.c -lm -o build/bench_h3_gemm_serial
 *   cc -std=c11 -O2 -mavx2 -mfma -fopenmp tools/bench_h3_gemm.c src/gemv_int8_fast.c -lm -o build/bench_h3_gemm_omp
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

void gemm_int8_f32_batched(const int8_t *B, const float *scale_b, const float *A, float *C,
                           int M, int K, int N);

#define H   5376
#define IH  7168
#define FD  14336

typedef struct { const char *name; int M, K; } mat_t;

static const mat_t MATS[7] = {
    {"q",   IH, H}, {"k", IH, H}, {"v", IH, H}, {"out", H, IH},
    {"ffg", FD, H}, {"ff1", FD, H}, {"ff2", H, FD},
};

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *xalloc(size_t n)
{
    void *p = malloc(n);
    if (!p) { fprintf(stderr, "OOM %zu\n", n); exit(2); }
    memset(p, 0, n);
    return p;
}

int main(int argc, char **argv)
{
    int Ns[8], nn = 0;
    for (int i = 1; i < argc && nn < 8; i++) Ns[nn++] = atoi(argv[i]);
    if (!nn) { Ns[nn++] = 128; Ns[nn++] = 1024; Ns[nn++] = 4096; }

    /* one block's weights, allocated once: 385 M int8 + 385 M/cols scales */
    typedef struct { int8_t *B; float *sc; float *C; } buf_t;
    buf_t b[7];
    size_t tot = 0;
    for (int i = 0; i < 7; i++) {
        b[i].B = (int8_t *)xalloc((size_t)MATS[i].M * MATS[i].K);
        b[i].sc = (float *)xalloc((size_t)MATS[i].M * sizeof(float));
        for (int r = 0; r < MATS[i].M; r++) {
            b[i].sc[r] = 0.005f;
            int8_t *row = b[i].B + (size_t)r * MATS[i].K;
            for (int c = 0; c < MATS[i].K; c++) row[c] = (int8_t)((r * 31 + c * 17) % 127 - 63);
        }
        tot += (size_t)MATS[i].M * MATS[i].K;
    }
    printf("weights per block: %.1f M int8 (%.0f MB), 50 blocks = %.2f G\n",
           tot / 1e6, tot / 1e6, tot * 50 / 1e9);

    int Nmax = 0;
    for (int i = 0; i < nn; i++) if (Ns[i] > Nmax) Nmax = Ns[i];
    float *A = (float *)xalloc((size_t)Nmax * FD * sizeof(float));
    for (size_t i = 0; i < (size_t)Nmax * FD; i++) A[i] = ((int)(i % 17) - 8) * 0.01f;
    for (int i = 0; i < 7; i++) b[i].C = (float *)xalloc((size_t)MATS[i].M * (size_t)Nmax * sizeof(float));

    for (int t = 0; t < nn; t++) {
        const int N = Ns[t];
        /* warm once */
        gemm_int8_f32_batched(b[0].B, b[0].sc, A, b[0].C, MATS[0].M, MATS[0].K, N);
        double t0 = now_s();
        for (int i = 0; i < 7; i++)
            gemm_int8_f32_batched(b[i].B, b[i].sc, A, b[i].C, MATS[i].M, MATS[i].K, N);
        double dt = now_s() - t0;
        double macs = (double)tot * N;
        printf("N=%5d  block=%8.3f s  %6.2f GFLOP/s (2 MAC)  %8.1f tokens/s  "
               "forward(50 blocks)=%7.1f s  take@4steps=%6.1f s  take@50steps=%6.1f s\n",
               N, dt, 2.0 * macs / dt / 1e9, N / dt, dt * 50.0, dt * 50.0 * 4.0, dt * 50.0 * 50.0);
        fflush(stdout);
    }

    /* reference point for a real take: 832x480, 124 frames, patch 1:2:2 */
    const int lat_t = (124 + 3) / 4, lat_h = 480 / 16, lat_w = 832 / 16;
    const int video_rows = lat_t * (lat_h / 2) * (lat_w / 2);
    const int seq = video_rows + 124 * 2 + 200;
    printf("\n832x480/124f: latent %dx%dx%d -> video rows %d, audio rows %d, ~text 200 => seq ~%d\n",
           lat_t, lat_h, lat_w, video_rows, 124 * 2, seq);
    return 0;
}
