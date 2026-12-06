/* bench_gemm_i4.c - INT4 weight kernel vs a double-precision reference on the same nibbles.
 *
 * Target: wubumm_vk_gemm_cmat_i4raw (shader gemm_coopmat_i4raw.comp), the int4 twin of the
 * shipped gemm_cmat_i8raw. Layout under test, exactly as the shader documents it:
 *   A [M,K] float16            (cmat_*raw consumes f16 activations)
 *   B [N,K] int4 nibbles, packed 8 per uint32, LOW nibble = even column
 *   S [N]   float per-row scale, used verbatim
 *   C [M,N] float
 *   element e = row*K + col ; byte = e>>1 ; nibble = e&7 ; value = n - (n>=8 ? 16 : 0)
 *
 * The reference sums in double from the *same* packed bytes, so an incorrect nibble order, a
 * missing sign extension or a transposed read shows up as a large max|d| instead of hiding
 * behind a plausible picture.
 *
 * build: link against the same object list as the engine (build/wubumm_vk2.obj,
 *        build/wubumm_gpu.obj, ...); see build_vk.sh for the canonical list.
 * usage: bench_gemm_i4.exe [M] [N] [K] [iters]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"

/* ---- minimal f16 round-trip so GPU and CPU see byte-identical activations ---- */
static uint16_t f2h(float f)
{
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  e    = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m    = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) return (uint16_t)(sign | 0x7C00u | (m ? 0x200u : 0u));
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t h = m >> shift;
        if ((m >> (shift - 1)) & 1u) h++;
        return (uint16_t)(sign | h);
    }
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t h = ((uint32_t)e << 10) | (m >> 13);
    if (m & 0x1000u) h++;                    /* round half up on the dropped bits */
    return (uint16_t)(sign | h);
}
static float h2f(uint16_t h)
{
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, o;
    if (e == 0)      { if (!m) o = s; else { int sh = 0; while (!(m & 0x400u)) { m <<= 1; sh++; } m &= 0x3FFu;
                                             o = s | ((uint32_t)(127 - 15 - sh) << 23) | (m << 13); } }
    else if (e == 31) { o = s | 0x7F800000u | (m << 13); }
    else              { o = s | ((e - 15 + 127) << 23) | (m << 13); }
    float f; memcpy(&f, &o, 4); return f;
}

/* pack q in [-8,7] as two's-complement nibbles, low nibble = even column */
static void pack_i4(uint32_t *packed, int N, int K)
{
    srand(4242);
    const size_t words = (size_t)N * ((size_t)(K + 7) / 8);
    memset(packed, 0, words * sizeof(uint32_t));
    for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k++) {
            int q = (rand() % 16) - 8;               /* full signed 4-bit range */
            size_t e = (size_t)n * K + k;
            size_t w = e >> 3, b = e & 7u;
            packed[w] |= ((uint32_t)(q & 0xF)) << (4 * (int)b);
        }
}

static void cpu_ref(const uint16_t *Ah, const uint32_t *B, const float *S, float *C,
                    int M, int N, int K, int rows, int NG, int G)
{
    for (int m = 0; m < rows; m++)
        for (int n = 0; n < N; n++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) {
                size_t e = (size_t)n * K + k;
                uint32_t nib = (B[e >> 3] >> (4 * (int)(e & 7u))) & 0xFu;
                int q = (int)nib - ((nib >= 8u) ? 16 : 0);       /* sign-extend 4-bit */
                float sc = NG > 1 ? S[(size_t)n * NG + (size_t)(k / G)] : S[n];
                double w = (double)q * (double)sc;
                acc += (double)h2f(Ah[(size_t)m * K + k]) * w;
            }
            C[(size_t)m * N + n] = (float)acc;
        }
}

int main(int argc, char **argv)
{
    int M = (argc > 1) ? atoi(argv[1]) : 128;
    int N = (argc > 2) ? atoi(argv[2]) : 128;
    int K = (argc > 3) ? atoi(argv[3]) : 64;
    int iters = (argc > 4) ? atoi(argv[4]) : 5;
    int exact = 0, G = 0, flat = 0;
    if (argc > 5) {
        const char *m = argv[5];
        if (strstr(m, "exact")) exact = 1;
        if (strstr(m, "flat")) flat = 1;
        const char *gp = strchr(m, 'g');
        if (gp) G = atoi(gp + 1);
    }
    if (M % 128 || N % 128 || K % 32) { printf("FAIL: need M%%128==0, N%%128==0, K%%32==0\n"); return 1; }

    if (G && (G % 32 || K % G)) { printf("FAIL: G must divide K and be a multiple of 32\n"); return 1; }
    const int NG = G ? (K / G) : 1;

    const int ref_rows = 8;
    const size_t awords = (size_t)M * K;
    const size_t bwords = (size_t)N * ((size_t)(K + 7) / 8);

    uint16_t *Ah  = malloc(awords * sizeof(uint16_t));
    uint32_t *B   = malloc(bwords * sizeof(uint32_t));
    float    *S   = malloc((size_t)N * NG * sizeof(float));
    float    *Ccpu = malloc((size_t)M * N * sizeof(float));
    float    *Cgpu = malloc((size_t)M * N * sizeof(float));
    if (!Ah || !B || !S || !Ccpu || !Cgpu) { printf("OOM\n"); return 1; }

    srand(999);
    for (size_t i = 0; i < awords; i++) Ah[i] = f2h(((float)(rand() % 20001) / 10000.0f) - 1.0f);
    pack_i4(B, N, K);
    for (int n = 0; n < N; n++)
        for (int g = 0; g < NG; g++)
            S[(size_t)n * NG + g] = 0.01f * (float)(1 + ((n + g) % 5));
    if (exact) {
        /* Exactness probe: A in {-1,0,1} and unit scales make every product an integer, and every
         * partial sum stays under 2048, so f16 holds them exactly. Any nibble-order or
         * sign-extension error therefore shows up as a NONZERO diff, with no rounding to hide it. */
        for (size_t i = 0; i < awords; i++) Ah[i] = f2h((float)((int)(i % 3u) - 1));
        /* with a group scale table, make the scales DIFFER per group so that a wrong group index
         * cannot cancel out. Scales are 1 or 2 ONLY: the largest possible partial sum is
         * K*7*2 = 1792 at K=128, which still fits f16's exact-integer range (2048). Using 1,2,4,8
         * made the "exact" test fail on f16 rounding, not on the kernel. */
        for (size_t q = 0; q < (size_t)N * NG; q++)
            S[q] = (G && !flat) ? (float)(1u << (unsigned)(q % (size_t)NG % 2u)) : 1.0f;
        cpu_ref(Ah, B, S, Ccpu, M, N, K, M, NG, G);          /* all rows: the check is exact everywhere */
    }

    memset(Cgpu, 0, (size_t)M * N * sizeof(float));
    if (!exact) {
        memset(Ccpu, 0, (size_t)M * N * sizeof(float));
        cpu_ref(Ah, B, S, Ccpu, M, N, K, ref_rows, NG, G);
    }
    const int cmp_rows = exact ? M : ref_rows;

    wubumm_gpu_t *g = wubumm_gpu_create();
    if (!wubumm_gpu_available(g)) { printf("NO GPU\n"); return 2; }
    wubumm_vk_ctx_t *ctx = wubumm_gpu_get_vk(g);

    wubumm_vk_buf_t *ba = wubumm_vk_buf_create(ctx, awords * sizeof(uint16_t), 1);
    wubumm_vk_buf_t *bb = wubumm_vk_buf_create(ctx, bwords * sizeof(uint32_t), 1);
    wubumm_vk_buf_t *bs = wubumm_vk_buf_create(ctx, (size_t)N * NG * sizeof(float), 1);
    wubumm_vk_buf_t *bc = wubumm_vk_buf_create(ctx, (size_t)M * N * sizeof(float), 1);
    wubumm_vk_buf_upload(ctx, ba, Ah, awords * sizeof(uint16_t));
    wubumm_vk_buf_upload(ctx, bb, B,  bwords * sizeof(uint32_t));
    wubumm_vk_buf_upload(ctx, bs, S,  (size_t)N * NG * sizeof(float));
    wubumm_vk_wait_uploads(ctx);

    int rc = G ? wubumm_vk_gemm_cmat_i4g(ctx, bc, ba, bb, bs,
                                        (uint32_t)M, (uint32_t)N, (uint32_t)K, 0u, (uint32_t)G)
               : wubumm_vk_gemm_cmat_i4raw(ctx, bc, ba, bb, bs,
                                           (uint32_t)M, (uint32_t)N, (uint32_t)K, 0u);
    if (rc != 0) { printf("FAIL: %s dispatch rc=%d (shader registered?)\n", G ? "i4g" : "i4raw", rc); return 4; }
    wubumm_vk_wait(ctx);
    wubumm_vk_buf_download(ctx, bc, Cgpu, (size_t)M * N * sizeof(float));

    double maxd = 0.0, rms = 0.0; int first_bad = -1;
    for (int m = 0; m < cmp_rows; m++)
        for (int n = 0; n < N; n++) {
            double d = fabs((double)Cgpu[(size_t)m * N + n] - (double)Ccpu[(size_t)m * N + n]);
            if (d > maxd) { maxd = d; first_bad = m * N + n; }
            rms += d * d;
        }
    rms = sqrt(rms / (double)(cmp_rows * N));

    double dot = 0, na = 0, nb = 0;
    for (int m = 0; m < cmp_rows; m++)
        for (int n = 0; n < N; n++) {
            double x = Cgpu[(size_t)m * N + n], y = Ccpu[(size_t)m * N + n];
            dot += x * y; na += x * x; nb += y * y;
        }
    double cos = (na > 0 && nb > 0) ? dot / (sqrt(na) * sqrt(nb)) : 0.0;

    printf("i4%s M=%d N=%d K=%d NG=%d G=%d\n", G ? "g" : "raw", M, N, K, NG, G);
    printf("  vs double ref: cos=%.9f  max|d|=%.6g  rms=%.6g\n", cos, maxd, rms);
    if (first_bad >= 0 && maxd > 1e-6)
        printf("  worst at row %d col %d: gpu=%.6g cpu=%.6g\n",
               first_bad / N, first_bad % N,
               Cgpu[first_bad], Ccpu[first_bad]);

               /* isolation dump: GPU output + the exact inputs, so an external script can test which
               * scale-indexing the shader actually implemented instead of guessing at it */
               if (argc > 6 && !strcmp(argv[6], "dump")) {
               FILE *fo = fopen("build/i4g_dump.bin", "wb");
               if (fo) {
               uint32_t hdr[6] = { (uint32_t)M, (uint32_t)N, (uint32_t)K, (uint32_t)NG, (uint32_t)G, 0u };
               fwrite(hdr, sizeof(uint32_t), 6, fo);
               fwrite(Cgpu, sizeof(float), (size_t)M * N, fo);
               fwrite(S, sizeof(float), (size_t)N * NG, fo);
               fwrite(B, sizeof(uint32_t), (size_t)N * K / 8u, fo);
               fwrite(Ah, sizeof(uint16_t), (size_t)M * K, fo);
               fclose(fo);
               printf("  dumped build/i4g_dump.bin\n");
               }
               }

    double t = 0.0;
    for (int i = 0; i < iters; i++) {
        double t0 = (double)clock() / CLOCKS_PER_SEC;
        if (G) wubumm_vk_gemm_cmat_i4g(ctx, bc, ba, bb, bs, (uint32_t)M, (uint32_t)N, (uint32_t)K, 0u, (uint32_t)G);
        else   wubumm_vk_gemm_cmat_i4raw(ctx, bc, ba, bb, bs, (uint32_t)M, (uint32_t)N, (uint32_t)K, 0u);
        wubumm_vk_wait(ctx);
        t += (double)clock() / CLOCKS_PER_SEC - t0;
    }
    t /= iters;
    printf("  %.4f s  (%.1f GFLOP/s at 2*M*N*K)\n", t, 2.0 * M * N * K / t / 1e9);
    if (exact) {
        int ok = (maxd == 0.0);
        printf("  EXACT probe: %s (max|d| must be exactly 0)\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 5;
    }
    return (cos >= 0.9999999 && maxd < 1e-2) ? 0 : 5;
}
