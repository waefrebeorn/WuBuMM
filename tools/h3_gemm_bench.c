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

    double flop = 2.0 * (double)M * (double)N * (double)K;
    printf("shape M=%u N=%u K=%u %s  %.3f ms/iter  %.1f GFLOPS\n",
           M, N, K, f16 ? "f16" : "f32", dt * 1e3, flop / dt / 1e9);
    printf("attn-as-GEMM projection: 32 heads x (QK + AV) = %.0f ms\n",
           32.0 * (2.0 * flop) / (flop / dt) * 1e3 * 0.5 * 2.0);
    return 0;
}
