/* bench_linear_t.c — how slow is the CPU token refiner's matmul, and what does AVX2 buy?
 *
 * Context: wubumm_h3_text_refine() runs a 2-block transformer on the CPU for every invocation,
 * through linear_t(), which is a scalar dot-product loop:
 *
 *     for m in M:                       // parallel
 *       for n in N:
 *         acc = 0; for k in K: acc += xm[k] * wn[k];
 *         om[n] = acc;
 *
 * MSVC does not reassociate floating point without /fp:fast, so that reduction stays scalar -
 * one FMA per iteration instead of eight. This benchmark measures the same shapes the refiner
 * actually uses, compares the scalar loop against an AVX2 8-wide version, and verifies they agree
 * to a tolerance that reflects the reordered sum (they will NOT be bit-identical, and that is the
 * point of measuring rather than assuming).
 *
 * CPU only, no device, no checkpoint.
 *
 * build: build_bench_linear.bat   usage: bench_linear_t.exe
 */
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* the engine's current implementation, verbatim in shape */
static void linear_naive(float *out, const float *x, const float *w, int M, int N, int K) {
    int m;
    #pragma omp parallel for schedule(static)
    for (m = 0; m < M; m++) {
        const float *xm = x + (size_t)m * K;
        float *om = out + (size_t)m * N;
        for (int n = 0; n < N; n++) {
            const float *wn = w + (size_t)n * K;
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += xm[k] * wn[k];
            om[n] = acc;
        }
    }
}

/* AVX2 variant: 8 FLOPs per instruction, unaligned loads (torch-style layouts are not padded) */
static void linear_avx2(float *out, const float *x, const float *w, int M, int N, int K) {
    int m;
    #pragma omp parallel for schedule(static)
    for (m = 0; m < M; m++) {
        const float *xm = x + (size_t)m * K;
        float *om = out + (size_t)m * N;
        for (int n = 0; n < N; n++) {
            const float *wn = w + (size_t)n * K;
            __m256 acc = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                const __m256 a = _mm256_loadu_ps(xm + k);
                const __m256 b = _mm256_loadu_ps(wn + k);
                acc = _mm256_fmadd_ps(a, b, acc);
            }
            /* horizontal add, then the tail */
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            lo = _mm_add_ps(lo, hi);
            lo = _mm_hadd_ps(lo, lo);
            lo = _mm_hadd_ps(lo, lo);
            float sum = _mm_cvtss_f32(lo);
            for (; k < K; k++) sum += xm[k] * wn[k];
            om[n] = sum;
        }
    }
}


/* MB tokens share each weight load. The naive loop re-streams the whole weight matrix once per
 * token (for ffn-up that is 76 x 14336 x 5376 x 4 B = 23 GB at ~13 GB/s), which is why AVX2 alone
 * only bought 1.2x - the loop is DRAM-bound, not FLOP-bound. Blocking over tokens divides the
 * weight traffic by MB. */
static void linear_blocked(float *out, const float *x, const float *w, int M, int N, int K,
                           int MB) {
    int m0;
    #pragma omp parallel for schedule(static)
    for (m0 = 0; m0 < M; m0 += MB) {
        const int mb = (M - m0 < MB) ? (M - m0) : MB;
        __m256 acc[16];
        for (int n = 0; n < N; n++) {
            const float *wn = w + (size_t)n * K;
            for (int j = 0; j < mb; j++) acc[j] = _mm256_setzero_ps();
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                const __m256 wv = _mm256_loadu_ps(wn + k);
                for (int j = 0; j < mb; j++) {
                    const __m256 xv = _mm256_loadu_ps(x + (size_t)(m0 + j) * K + k);
                    acc[j] = _mm256_fmadd_ps(xv, wv, acc[j]);
                }
            }
            for (int j = 0; j < mb; j++) {
                __m128 lo = _mm256_castps256_ps128(acc[j]);
                __m128 hi = _mm256_extractf128_ps(acc[j], 1);
                lo = _mm_add_ps(lo, hi);
                lo = _mm_hadd_ps(lo, lo);
                lo = _mm_hadd_ps(lo, lo);
                float sum = _mm_cvtss_f32(lo);
                for (int kk = k; kk < K; kk++) sum += x[(size_t)(m0 + j) * K + kk] * wn[kk];
                out[(size_t)(m0 + j) * N + n] = sum;
            }
        }
    }
}

static unsigned rng = 12345u;
static float frand(void) {
    rng = rng * 1664525u + 1013904223u;
    return (float)(rng >> 8) / 16777216.0f * 2.0f - 1.0f;
}

int main(void) {
    /* the shapes wubumm_h3_text_refine actually runs (M = 76 prompt tokens, H = 5376) */
    const int M = 76;
    const struct { const char *name; int N, K; } shapes[] = {
        { "condition_proj  5120->5376", 5376, 5120 },
        { "block qkv-ish   5376->5376", 5376, 5376 },
        { "block ffn  up  5376->14336", 14336, 5376 },
        { "block ffn  dn 14336->5376 ", 5376, 14336 },
    };
    const int ns = (int)(sizeof shapes / sizeof shapes[0]);

    printf("threads: %d\n\n", omp_get_max_threads());
    printf("%-28s %10s %10s %8s   %10s %10s %8s\n",
           "shape", "naive ms", "GFLOPS", "vs AVX2", "avx2 ms", "GFLOPS", "speedup");

    double tot_naive = 0.0, tot_avx = 0.0;
    int fails = 0;

    for (int s = 0; s < ns; s++) {
        const int N = shapes[s].N, K = shapes[s].K;
        float *x = malloc((size_t)M * K * sizeof(float));
        float *w = malloc((size_t)N * K * sizeof(float));
        float *o1 = malloc((size_t)M * N * sizeof(float));
        float *o2 = malloc((size_t)M * N * sizeof(float));
        if (!x || !w || !o1 || !o2) { printf("oom\n"); return 1; }
        for (size_t i = 0; i < (size_t)M * K; i++) x[i] = frand();
        for (size_t i = 0; i < (size_t)N * K; i++) w[i] = frand();

        double t0 = now_sec();
        linear_naive(o1, x, w, M, N, K);
        double tnaive = now_sec() - t0;

        t0 = now_sec();
        linear_avx2(o2, x, w, M, N, K);
        double tavx = now_sec() - t0;

        const double macs = (double)M * (double)N * (double)K;
        /* reordered summation: expect ~1e-5 relative, not bit equality */
        double maxdiff = 0.0, maxval = 0.0;
        for (size_t i = 0; i < (size_t)M * N; i++) {
            const double d = fabs((double)o1[i] - (double)o2[i]);
            if (d > maxdiff) maxdiff = d;
            if (fabs((double)o1[i]) > maxval) maxval = fabs((double)o1[i]);
        }
        const double rel = maxval > 0 ? maxdiff / maxval : 0.0;
        const int ok = rel < 1e-5;
        if (!ok) fails++;

        printf("%-28s %10.2f %10.2f %8s   %10.2f %10.2f %7.2fx %s\n", shapes[s].name,
               tnaive * 1e3, macs / tnaive / 1e9, "", tavx * 1e3, macs / tavx / 1e9,
               tnaive / (tavx > 0 ? tavx : 1e-9), ok ? "" : "MISMATCH");

        for (int mb = 4; mb <= 16; mb *= 2) {
            float *o3 = malloc((size_t)M * N * sizeof(float));
            double t2 = now_sec();
            linear_blocked(o3, x, w, M, N, K, mb);
            double tb = now_sec() - t2;
            double md = 0.0, mv = 0.0;
            for (size_t i = 0; i < (size_t)M * N; i++) {
                double d = fabs((double)o1[i] - (double)o3[i]);
                if (d > md) md = d;
                if (fabs((double)o1[i]) > mv) mv = fabs((double)o1[i]);
            }
            double r = mv > 0 ? md / mv : 0.0;
            if (r >= 1e-5) fails++;
            printf("    MB=%-2d %38.2f ms %10.2f GFLOPS %7.2fx %s\n", mb, tb * 1e3,
                   macs / tb / 1e9, tnaive / (tb > 0 ? tb : 1e-9), r < 1e-5 ? "" : "MISMATCH");
            free(o3);
        }

        tot_naive += tnaive;
        tot_avx += tavx;
        free(x); free(w); free(o1); free(o2);
    }

    /* two blocks of the refiner, so double the block shapes */
    const double blocks_naive = 2.0 * (tot_naive) ;
    printf("\nsum of one pass over all four shapes: naive %.2f s, avx2 %.2f s, %.2fx\n",
           blocks_naive, 2.0 * tot_avx, tot_naive / (tot_avx > 0 ? tot_avx : 1e-9));
    printf("(the refiner runs the two block shapes twice and condition_proj once)\n");

    printf("\n%s (%d shape(s) disagreed beyond tolerance)\n",
           fails ? "RESULT: FAIL" : "RESULT: PASS", fails);
    return fails ? 1 : 0;
}
