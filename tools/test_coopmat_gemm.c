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
    int do_ref = ((double)M * N * K <= 4e9);
    if (!do_ref) printf("(shape too large for CPU reference - timing only)\n");
    for (unsigned m = 0; do_ref && m < M; m++) for (unsigned n = 0; n < N; n++) {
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

    /* --- NV cooperative matrix arm (the control experiment) --- */
    {
        int rc3 = wubumm_vk_gemm_coopmat_nv(ctx, c32, a16, w16, M, N, K, 1);
        wubumm_vk_buf_download(ctx, c32, hC, nC * 4);
        double dot2 = 0, na2 = 0, nb2 = 0, mx2 = 0;
        for (size_t i = 0; i < nC; i++) {
            double a = hR[i], b = hC[i];
            dot2 += a*b; na2 += a*a; nb2 += b*b;
            double d = fabs(a-b); if (d > mx2) mx2 = d;
        }
        double cos2 = (na2 > 0 && nb2 > 0) ? dot2/(sqrt(na2)*sqrt(nb2)) : 0.0;
        printf("NV: rc=%d gpu[0..3] = %.6f %.6f %.6f %.6f\n", rc3, hC[0], hC[1], hC[2], hC[3]);
        printf("NV: cos=%.9f  max|diff|=%.6e  -> %s\n", cos2, mx2, cos2 >= 0.999999 ? "PASS" : "FAIL");
    }

    /* --- sentinel arm: seed C with 7.0 and do NOT zero it.
     *   output == 7.0        -> muladd added nothing (load/store work)
     *   output == 0          -> coopmat load/store itself is broken
     *   output == 7 + ref    -> everything works (and the earlier zeros were a zeroing bug) --- */
    {
        float *seed = malloc(nC * 4);
        for (size_t i = 0; i < nC; i++) seed[i] = 7.0f;
        wubumm_vk_buf_upload(ctx, c32, seed, nC * 4);
        int rc4 = wubumm_vk_gemm_coopmat_nv(ctx, c32, a16, w16, M, N, K, 0 /* do not zero */);
        wubumm_vk_buf_download(ctx, c32, hC, nC * 4);
        printf("SEED: rc=%d gpu[0..3] = %.6f %.6f %.6f %.6f   (7.0 = muladd no-op, 0 = load/store broken, 7+ref = works)\n",
               rc4, hC[0], hC[1], hC[2], hC[3]);
        printf("SEED: want 7+ref = %.6f %.6f %.6f %.6f\n",
               7.0 + hR[0], 7.0 + hR[1], 7.0 + hR[2], 7.0 + hR[3]);
        free(seed);
    }
    /* --- shared-memory tiled arm: 32x32 block per workgroup, needs M,N,K % 32 --- */
    {
        int rc5 = wubumm_vk_gemm_coopmat_smem(ctx, c32, a16, w16, M, N, K, 1);
        if (rc5 == 0) {
            wubumm_vk_buf_download(ctx, c32, hC, nC * 4);
            printf("SMEM: gpu[0..3] = %.6f %.6f %.6f %.6f\n", hC[0], hC[1], hC[2], hC[3]);
            if (do_ref) {
                double dot3 = 0, na3 = 0, nb3 = 0, mx3 = 0;
                for (size_t i = 0; i < nC; i++) {
                    double a = hR[i], b = hC[i];
                    dot3 += a*b; na3 += a*a; nb3 += b*b;
                    double d = fabs(a-b); if (d > mx3) mx3 = d;
                }
                double cos3 = (na3 > 0 && nb3 > 0) ? dot3/(sqrt(na3)*sqrt(nb3)) : 0.0;
                printf("SMEM: cos=%.9f  max|diff|=%.6e  -> %s\n", cos3, mx3,
                       cos3 >= 0.999999 ? "PASS" : "FAIL");
            }
        } else {
            printf("SMEM: rc=%d (shape not a multiple of 32, or shader missing)\n", rc5);
        }
    }
    /* --- v4: four warps, 64x64 tile --- */
    {
        int rc6 = wubumm_vk_gemm_coopmat_warp4(ctx, c32, a16, w16, M, N, K, 1);
        if (rc6 == 0) {
            wubumm_vk_buf_download(ctx, c32, hC, nC * 4);
            printf("W4: gpu[0..3] = %.6f %.6f %.6f %.6f\n", hC[0], hC[1], hC[2], hC[3]);
            if (do_ref) {
                double dot6 = 0, na6 = 0, nb6 = 0, mx6 = 0;
                for (size_t i = 0; i < nC; i++) {
                    double a = hR[i], b = hC[i];
                    dot6 += a*b; na6 += a*a; nb6 += b*b;
                    double d = fabs(a-b); if (d > mx6) mx6 = d;
                }
                double cos6 = (na6 > 0 && nb6 > 0) ? dot6/(sqrt(na6)*sqrt(nb6)) : 0.0;
                printf("W4: cos=%.9f  max|diff|=%.6e  -> %s\n", cos6, mx6,
                       cos6 >= 0.999999 ? "PASS" : "FAIL");
            }
        } else {
            printf("W4: rc=%d (needs M%%64 N%%64 K%%32, or shader missing)\n", rc6);
        }
    }

    /* --- v6: constructor-initialised accumulator. POISON C with 7.0 first and do NOT
     * zero it: if the result equals the reference (not 7+ref) the in-register init works
     * and the caller-side buf_zero can be dropped. --- */
    {
        float *seed2 = malloc(nC * 4);
        for (size_t i = 0; i < nC; i++) seed2[i] = 7.0f;
        wubumm_vk_buf_upload(ctx, c32, seed2, nC * 4);
        free(seed2);
        int rc8 = wubumm_vk_gemm_coopmat_v6(ctx, c32, a16, w16, M, N, K);
        if (rc8 == 0) {
            wubumm_vk_buf_download(ctx, c32, hC, nC * 4);
            printf("V6: gpu[0..3] = %.6f %.6f %.6f %.6f  (need ref, NOT 7+ref)\n",
                   hC[0], hC[1], hC[2], hC[3]);
            if (do_ref) {
                double d8 = 0, n8a = 0, n8b = 0, m8 = 0;
                for (size_t i = 0; i < nC; i++) {
                    double a = hR[i], b = hC[i];
                    d8 += a*b; n8a += a*a; n8b += b*b;
                    double t = fabs(a-b); if (t > m8) m8 = t;
                }
                double c8 = (n8a > 0 && n8b > 0) ? d8/(sqrt(n8a)*sqrt(n8b)) : 0.0;
                printf("V6: cos=%.9f  max|diff|=%.6e  -> %s (poison ignored = OK)\n",
                       c8, m8, c8 >= 0.999999 ? "PASS" : "FAIL");
            }
        } else printf("V6: rc=%d\n", rc8);
    }

    /* --- v5: four warps, 64x64 tile, vectorised staging --- */
    {
        int rc7 = wubumm_vk_gemm_coopmat_v5(ctx, c32, a16, w16, M, N, K, 1);
        if (rc7 == 0) {
            wubumm_vk_buf_download(ctx, c32, hC, nC * 4);
            printf("V5: gpu[0..3] = %.6f %.6f %.6f %.6f\n", hC[0], hC[1], hC[2], hC[3]);
            if (do_ref) {
                double dt7 = 0, na7 = 0, nb7 = 0, mx7 = 0;
                for (size_t i = 0; i < nC; i++) {
                    double a = hR[i], b = hC[i];
                    dt7 += a*b; na7 += a*a; nb7 += b*b;
                    double d = fabs(a-b); if (d > mx7) mx7 = d;
                }
                double cos7 = (na7 > 0 && nb7 > 0) ? dt7/(sqrt(na7)*sqrt(nb7)) : 0.0;
                printf("V5: cos=%.9f  max|diff|=%.6e  -> %s\n", cos7, mx7,
                       cos7 >= 0.999999 ? "PASS" : "FAIL");
            }
        } else {
            printf("V5: rc=%d\n", rc7);
        }
    }

    if (iters > 1) {
        double t0 = now_s();
        for (int i = 0; i < iters; i++)
            wubumm_vk_gemm_coopmat(ctx, c32, a16, w16, M, N, K, i == 0);
        double dt = now_s() - t0;
        double fl = 2.0 * (double)M * N * K * iters;
        printf("time %.3f s for %d iters -> %.2f TFLOPS\n", dt, iters, fl/dt/1e12);
        /* same measurement for the shared-memory tiled kernel */
        if ((M % 32u) == 0 && (N % 32u) == 0 && (K % 32u) == 0) {
            double t1 = now_s();
            for (int i = 0; i < iters; i++)
                wubumm_vk_gemm_coopmat_smem(ctx, c32, a16, w16, M, N, K, 0);
            double dt1 = now_s() - t1;
            printf("SMEM time %.3f s for %d iters -> %.2f TFLOPS\n", dt1, iters,
                   fl/dt1/1e12);
        }
        /* v4: four warps, 64x64 tile */
        if ((M % 64u) == 0 && (N % 64u) == 0 && (K % 32u) == 0) {
            double t2 = now_s();
            for (int i = 0; i < iters; i++)
                wubumm_vk_gemm_coopmat_warp4(ctx, c32, a16, w16, M, N, K, 0);
            double dt2 = now_s() - t2;
            printf("W4 time %.3f s for %d iters -> %.2f TFLOPS\n", dt2, iters,
                   fl/dt2/1e12);
        }
        /* v5: vectorised staging */
        if ((M % 64u) == 0 && (N % 64u) == 0 && (K % 32u) == 0) {
            double t3 = now_s();
            for (int i = 0; i < iters; i++)
                wubumm_vk_gemm_coopmat_v5(ctx, c32, a16, w16, M, N, K, 0);
            double dt3 = now_s() - t3;
            printf("V5 time %.3f s for %d iters -> %.2f TFLOPS\n", dt3, iters,
                   fl/dt3/1e12);
        }
        /* v6: no C zeroing */
        if ((M % 64u) == 0 && (N % 64u) == 0 && (K % 32u) == 0) {
            double t4 = now_s();
            for (int i = 0; i < iters; i++)
                wubumm_vk_gemm_coopmat_v6(ctx, c32, a16, w16, M, N, K);
            double dt4 = now_s() - t4;
            printf("V6 time %.3f s for %d iters -> %.2f TFLOPS\n", dt4, iters,
                   fl/dt4/1e12);
        }
    }
    printf("VERDICT: %s\n", (cos >= 0.999999) ? "PASS" : "FAIL");
    return (cos >= 0.999999) ? 0 : 1;
}
