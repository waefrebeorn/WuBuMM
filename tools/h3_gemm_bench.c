/* h3_gemm_bench.c -- measure the tiled GEMM kernel on the exact attention shapes.
 *
 * Why: attention-as-GEMM projects to 149 ms (at 178 GFLOPS) versus the current bespoke attention shader's
 * 385 ms, but that only holds if the tiled kernel keeps most of its efficiency at K=head_dim=64 and N=64,
 * where the K loop is a single tile iteration. This bench answers that with a number instead of an argument.
 *
 * Usage: build/h3_gemm_bench.exe <M> <N> <K> [iters]
 *   QK^T shape: 1797 1797 64      AV shape: 1797 64 1797      out-proj (reference): 1797 2048 2048
 *
 * Build: gcc -std=c11 -O2 -Isrc -o build/h3_gemm_bench.exe tools/h3_gemm_bench.c \
 *            src/wubumm_vk2.c src/wubumm_safetensors.c src/wubumm_convrot.c src/h3vk2_wload.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <windows.h>
#include "wubumm_vk2.h"

/* float -> IEEE half, so the f16 bench needs no external library (MSVC has no _Float16 in C mode). */
static unsigned short float_to_half(float f) {
    unsigned x; memcpy(&x, &f, 4);
    unsigned sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xffu) - 127 + 15;
    unsigned mant = x & 0x7fffffu;
    if (exp <= 0) return (unsigned short)sign;
    if (exp >= 31) return (unsigned short)(sign | 0x7c00u);
    return (unsigned short)(sign | ((unsigned)exp << 10) | (mant >> 13));
}

static double now_s(void) {
    static LARGE_INTEGER f; static int init = 0;
    LARGE_INTEGER c;
    if (!init) { QueryPerformanceFrequency(&f); init = 1; }
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s <M> <N> <K> [iters]\n", argv[0]); return 2; }
    uint32_t M = (uint32_t)atoi(argv[1]), N = (uint32_t)atoi(argv[2]), K = (uint32_t)atoi(argv[3]);
    int iters = argc > 4 ? atoi(argv[4]) : 20;

    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "vk create failed\n"); return 1; }
    int f16 = (argc > 5 && strcmp(argv[5], "f16") == 0);
    int sid = wubumm_vk_shader_id(vk, f16 ? "gemm_tiled_f16_shader" : "gemm_tiled_shader");
    if (sid < 0) { fprintf(stderr, "%s not registered\n", f16 ? "gemm_tiled_f16_shader" : "gemm_tiled_shader"); return 1; }

    size_t esz = f16 ? 2u : 4u;
    size_t ab = (size_t)M * K * esz;
    size_t bb = (size_t)K * N * esz;
    size_t cb = (size_t)M * N * sizeof(float);   /* accumulate output stays f32 either way */
    wubumm_vk_buf_t *A = wubumm_vk_buf_create(vk, ab, 0);
    wubumm_vk_buf_t *B = wubumm_vk_buf_create(vk, bb, 0);
    wubumm_vk_buf_t *C = wubumm_vk_buf_create(vk, cb, 0);
    if (!A || !B || !C) { fprintf(stderr, "buffer alloc failed\n"); return 1; }
    void *va = malloc(ab), *vb = malloc(bb);
    if (f16) {
        unsigned short *ha = va, *hb = vb;
        for (size_t i = 0; i < (size_t)M * K; i++) ha[i] = float_to_half(0.01f * (float)(i % 97) - 0.48f);
        for (size_t i = 0; i < (size_t)K * N; i++) hb[i] = float_to_half(0.01f * (float)(i % 89) - 0.44f);
    } else {
        float *fa = va, *fb = vb;
        for (size_t i = 0; i < (size_t)M * K; i++) fa[i] = 0.01f * (float)(i % 97) - 0.48f;
        for (size_t i = 0; i < (size_t)K * N; i++) fb[i] = 0.01f * (float)(i % 89) - 0.44f;
    }
    wubumm_vk_buf_upload(vk, A, va, ab);
    wubumm_vk_buf_upload(vk, B, vb, bb);
    free(va); free(vb);

    uint32_t p[6] = { M, N, K, 0, 0, 0 };
    wubumm_vk_buf_t *bufs[3] = { A, B, C };
    /* warm-up (shader module + pipeline already created at registration, but the first dispatch pays
     * descriptor and command-buffer costs that would otherwise pollute the timing) */
    wubumm_vk_dispatch(vk, sid, bufs, 3, p, 6, (N + 63) / 64, (M + 63) / 64, 1);
    wubumm_vk_wait(vk);

    double t0 = now_s();
    for (int i = 0; i < iters; i++)
        wubumm_vk_dispatch(vk, sid, bufs, 3, p, 6, (N + 63) / 64, (M + 63) / 64, 1);
    wubumm_vk_wait(vk);
    double dt = (now_s() - t0) / (double)iters;

    /* Correctness check: the bench has only ever proven SPEED. A kernel can be fast and wrong, and one was:
     * attention-as-GEMM came out at 10x too small in amplitude on the K=1797 shape, so verify against a CPU
     * reference on the exact shape the attention path uses. */
    {
        float *Cg = malloc(cb);
        wubumm_vk_buf_download(vk, C, Cg, cb);
        double *Cr = calloc((size_t)M * N, sizeof(double));
        double dot = 0, na = 0, nb = 0, sumsq_ref = 0, sumsq_gpu = 0;
        if (f16) {
            unsigned short *ha = malloc(ab), *hb = malloc(bb);
            /* regenerate the same deterministic inputs as half, then widen for the reference */
            for (size_t i = 0; i < (size_t)M * K; i++) ha[i] = float_to_half(0.01f * (float)(i % 97) - 0.48f);
            for (size_t i = 0; i < (size_t)K * N; i++) hb[i] = float_to_half(0.01f * (float)(i % 89) - 0.44f);
            for (uint32_t i = 0; i < M; i++)
                for (uint32_t j = 0; j < N; j++) {
                    double acc = 0;
                    for (uint32_t k = 0; k < K; k++) {
                        float fa2, fb2; unsigned short h2;
                        h2 = ha[i * K + k]; { unsigned s2 = (h2 & 0x8000u) << 16; int e2 = (h2 >> 10) & 0x1f; unsigned m2 = h2 & 0x3ffu;
                            unsigned b2; if (e2 == 0) b2 = (m2 == 0) ? s2 : 0; else if (e2 == 31) b2 = s2 | 0x7f800000u;
                            else b2 = s2 | ((unsigned)(e2 - 15 + 127) << 23) | (m2 << 13); memcpy(&fa2, &b2, 4); }
                        h2 = hb[j * K + k]; { unsigned s2 = (h2 & 0x8000u) << 16; int e2 = (h2 >> 10) & 0x1f; unsigned m2 = h2 & 0x3ffu;
                            unsigned b2; if (e2 == 0) b2 = (m2 == 0) ? s2 : 0; else if (e2 == 31) b2 = s2 | 0x7f800000u;
                            else b2 = s2 | ((unsigned)(e2 - 15 + 127) << 23) | (m2 << 13); memcpy(&fb2, &b2, 4); }
                        acc += (double)fa2 * (double)fb2;
                    }
                    Cr[i * N + j] = acc;
                }
            free(ha); free(hb);
        } else {
            for (uint32_t i = 0; i < M; i++)
                for (uint32_t j = 0; j < N; j++) {
                    double acc = 0;
                    for (uint32_t k = 0; k < K; k++)
                        acc += (double)(0.01f * (float)(((size_t)i * K + k) % 97) - 0.48f) *
                               (double)(0.01f * (float)(((size_t)j * K + k) % 89) - 0.44f);
                    Cr[i * N + j] = acc;
                }
        }
        for (size_t z = 0; z < (size_t)M * N; z++) {
            double g = (double)Cg[z];
            dot += g * Cr[z]; sumsq_ref += Cr[z] * Cr[z]; sumsq_gpu += g * g;
        }
        na = sumsq_ref; nb = sumsq_gpu;
        double cs = (na > 0 && nb > 0) ? dot / sqrt(na * nb) : 0.0;
        printf("correctness vs CPU: cos %.6f   rms_gpu %.6f  rms_ref %.6f  (ratio %.4f) ", cs,
               sqrt(sumsq_gpu / ((double)M * N)), sqrt(sumsq_ref / ((double)M * N)),
               (sumsq_ref > 0) ? sqrt(sumsq_gpu / sumsq_ref) : 0.0);
        fputc(10, stdout);
    }

    double flop = 2.0 * (double)M * (double)N * (double)K;
    printf("shape M=%u N=%u K=%u %s  %.3f ms/iter  %.1f GFLOPS\n",
           M, N, K, f16 ? "f16" : "f32", dt * 1e3, flop / dt / 1e9);
    printf("attn-as-GEMM projection: 32 heads x (QK + AV) = %.0f ms\n",
           32.0 * (2.0 * flop) / (flop / dt) * 1e3 * 0.5 * 2.0);
    return 0;
}
