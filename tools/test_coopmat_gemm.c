// test_coopmat_gemm.c — does the Vulkan cooperative-matrix GEMM compute the right numbers?
// Builds its own Vulkan context via the engine, uploads a small problem, runs the
// tensor-core path, and compares against a CPU double-precision reference.
//
//   PASS requires cos >= 0.999999 and a sane max_abs, plus reported TFLOPS.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <immintrin.h>
#include <windows.h>
#include "wubumm_vk2.h"

static double now_s(void) {
    LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)f.QuadPart;
}

/* Self-contained IEEE binary16 conversions: F16C intrinsics did not link here. */
static unsigned short f2h(float f) {
    unsigned x; memcpy(&x, &f, 4);
    unsigned sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xffu);
    unsigned mant = x & 0x7fffffu;
    if (exp == 0xff) return (unsigned short)(sign | 0x7c00u | (mant ? 0x200u : 0u));
    int ne = exp - 127 + 15;
    if (ne >= 0x1f) return (unsigned short)(sign | 0x7c00u);
    if (ne <= 0) {
        if (ne < -10) return (unsigned short)sign;
        mant |= 0x800000u;
        int shift = 14 - ne;
        unsigned h = mant >> shift;
        if (mant & (1u << (shift - 1))) h++;
        return (unsigned short)(sign | h);
    }
    unsigned h = sign | ((unsigned)ne << 10) | (mant >> 13);
    if (mant & 0x1000u) h++;
    return (unsigned short)h;
}

static float h2f(unsigned short h) {
    unsigned sign = (unsigned)(h & 0x8000u) << 16;
    unsigned exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu, x;
    if (exp == 0) {
        if (mant == 0) x = sign;
        else {
            int e = 127 - 15 + 1;
            while (!(mant & 0x400u)) { mant <<= 1; e--; }
            mant &= 0x3ffu;
            x = sign | ((unsigned)e << 23) | (mant << 13);
        }
    } else if (exp == 0x1f) {
        x = sign | 0x7f800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &x, 4); return f;
}

static void fill(float *a, size_t n, unsigned seed) {
    unsigned s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        a[i] = ((float)((s >> 8) & 0xffff) / 32768.0f) - 1.0f;   /* [-1, 1) */
    }
}

int main(int argc, char **argv) {
    unsigned M = (argc > 1) ? (unsigned)atoi(argv[1]) : 64;
    unsigned N = (argc > 2) ? (unsigned)atoi(argv[2]) : 64;
    unsigned K = (argc > 3) ? (unsigned)atoi(argv[3]) : 64;
    int iters = (argc > 4) ? atoi(argv[4]) : 1;
    printf("coopmat GEMM test: M=%u N=%u K=%u\n", M, N, K);

    wubumm_vk_ctx_t *ctx = wubumm_vk2_create();
    if (!ctx) { printf("FAIL: vk2_create\n"); return 1; }
    if (!wubumm_vk_has_coopmat()) { printf("FAIL: cooperative matrix not available\n"); return 1; }

    size_t nA = (size_t)M * K, nW = (size_t)N * K, nC = (size_t)M * N;
    float *hA = malloc(nA * 4), *hC = malloc(nC * 4);
    float *hR = malloc(nC * 4);
    unsigned short *hW16 = malloc(nW * 2);
    if (!hA || !hC || !hR || !hW16) { printf("FAIL: host alloc\n"); return 1; }
    fill(hA, nA, 12345u);
    float *hWf = malloc(nW * 4);
    fill(hWf, nW, 999u);
    for (size_t i = 0; i < nW; i++) hW16[i] = f2h(hWf[i]);

    wubumm_vk_buf_t *a32 = wubumm_vk_buf_create(ctx, nA * 4, 0);
    wubumm_vk_buf_t *a16 = wubumm_vk_buf_create(ctx, nA * 2, 0);
    wubumm_vk_buf_t *w16 = wubumm_vk_buf_create(ctx, nW * 2, 0);
    wubumm_vk_buf_t *c32 = wubumm_vk_buf_create(ctx, nC * 4, 0);
    if (!a32 || !a16 || !w16 || !c32) { printf("FAIL: buffer create\n"); return 1; }

    wubumm_vk_buf_upload(ctx, a32, hA, nA * 4);
    wubumm_vk_buf_upload(ctx, w16, hW16, nW * 2);

    int rc1 = wubumm_vk_f32_to_f16(ctx, a16, a32, (uint32_t)nA);
    printf("f32_to_f16 rc=%d\n", rc1);
    { unsigned short *chk = malloc(nA * 2);
      wubumm_vk_buf_download(ctx, a16, chk, nA * 2);
      printf("a16[0..3] as f32 = %.6f %.6f %.6f %.6f  (want %.6f %.6f %.6f %.6f)\n",
             h2f(chk[0]), h2f(chk[1]), h2f(chk[2]), h2f(chk[3]),
             h2f(f2h(hA[0])), h2f(f2h(hA[1])), h2f(f2h(hA[2])), h2f(f2h(hA[3])));
      free(chk); }
    int rc2 = wubumm_vk_gemm_coopmat(ctx, c32, a16, w16, M, N, K, 1);
    printf("gemm rc=%d\n", rc2);
    if (rc1 != 0 || rc2 != 0) { printf("FAIL: dispatch error\n"); return 1; }
    wubumm_vk_buf_download(ctx, c32, hC, nC * 4);

    /* CPU reference in double, using the SAME F16-rounded operands the GPU saw */
    float *hA16_as_f32 = malloc(nA * 4);
    for (size_t i = 0; i < nA; i++) hA16_as_f32[i] = h2f(f2h(hA[i]));
    float *hW16_as_f32 = malloc(nW * 4);
    for (size_t i = 0; i < nW; i++) hW16_as_f32[i] = h2f(hW16[i]);
    for (unsigned m = 0; m < M; m++) for (unsigned n = 0; n < N; n++) {
        double acc = 0.0;
        for (unsigned k = 0; k < K; k++) acc += (double)hA16_as_f32[(size_t)m*K+k] * (double)hW16_as_f32[(size_t)n*K+k];
        hR[(size_t)m*N+n] = (float)acc;
    }

    double dot = 0, na = 0, nb = 0, mx = 0, se = 0;
    for (size_t i = 0; i < nC; i++) {
        double a = hR[i], b = hC[i];
        dot += a*b; na += a*a; nb += b*b;
        double d = fabs(a-b); se += d*d; if (d > mx) mx = d;
    }
    double cos = (na > 0 && nb > 0) ? dot / (sqrt(na)*sqrt(nb)) : 0.0;
    printf("ref[0..3]  = %.6f %.6f %.6f %.6f\n", hR[0], hR[1], hR[2], hR[3]);
    printf("gpu[0..3]  = %.6f %.6f %.6f %.6f\n", hC[0], hC[1], hC[2], hC[3]);
    printf("probe: gpu[4]=%.6f  want a16[0]=%.6f | gpu[5]=%.6f  want w16[0]=%.6f\n",
           hC[4], h2f(f2h(hA[0])), hC[5], h2f(hW16[0]));
    printf("cos=%.9f  rms|diff|=%.6e  max|diff|=%.6e\n", cos, sqrt(se/(double)nC), mx);

    if (iters > 1) {
        double t0 = now_s();
        for (int i = 0; i < iters; i++)
            wubumm_vk_gemm_coopmat(ctx, c32, a16, w16, M, N, K, i == 0);
        double dt = now_s() - t0;
        double fl = 2.0 * (double)M * N * K * iters;
        printf("time %.3f s for %d iters -> %.2f TFLOPS\n", dt, iters, fl / dt / 1e12);
    }
    printf("VERDICT: %s\n", (cos >= 0.999999 && mx < 1e-3) ? "PASS" : "FAIL");
    return (cos >= 0.999999 && mx < 1e-3) ? 0 : 1;
}
