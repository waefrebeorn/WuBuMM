/* tools/bench_f16cm.c — correctness and throughput for the source-built f16 cooperative-matrix GEMM
 * (src/vulkan/gemm_f16cm.comp, wrapper wubumm_vk_gemm_f16cm).
 *
 * The blob kernels (v5..v10) already reach ~16 TFLOP/s, but they have no source, so this kernel has to earn its place:
 *  - numeric parity against a double reference on the same f16 inputs (sampled rows AND the last column, so tile edges
 *    are covered), gate cos >= 0.999999 and rel_L2 <= 1e-3 (f16 inputs, f32 accumulation);
 *  - latency against the blob path on the identical shape, which is the only claim that matters.
 *
 * I8CM_DEBUG-free debug hook: F16CM_DEBUG=1 runs a 128x128 identity test (W[n][k] = (k==n)) where C must equal A.
 *
 * usage: bench_f16cm [M N K]   (defaults 2048 5376 14336)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "h3vk2_f16.h"
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"

static float half2f(uint16_t h) {   /* local, so this tool does not depend on a GCC-only inline */
    const uint32_t s = (h >> 15) & 1u, e0 = (h >> 10) & 0x1fu, m0 = h & 0x3ffu;
    uint32_t o;
    if (e0 == 0u) {
        if (m0 == 0u) { o = s << 31; }
        else {
            uint32_t e = 127u - 15u + 1u, m = m0;
            while (!(m & 0x400u)) { m <<= 1; e--; }
            m &= 0x3ffu;
            o = (s << 31) | (e << 23) | (m << 13);
        }
    } else if (e0 == 31u) {
        o = (s << 31) | 0x7f800000u | (m0 << 13);
    } else {
        o = (s << 31) | ((e0 - 15u + 127u) << 23) | (m0 << 13);
    }
    float f;
    memcpy(&f, &o, 4);
    return f;
}

static double now_ms(void) {
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    uint32_t M = 2048, N = 5376, K = 14336;
    if (argc >= 4) { M = (uint32_t)atoi(argv[1]); N = (uint32_t)atoi(argv[2]); K = (uint32_t)atoi(argv[3]); }

    wubumm_gpu_t *gpu = wubumm_gpu_create();
    wubumm_vk_ctx_t *vk = wubumm_gpu_get_vk(gpu);
    if (!vk) { fprintf(stderr, "no vulkan context\n"); return 2; }

    if (getenv("F16CM_DEBUG")) {
        /* A[m][k] = m*0.25 + k*0.001 (exactly representable in f16 for these ranges), W = identity, so C == A. */
        const uint32_t dim = 128, kk = (uint32_t)atoi(getenv("F16CM_K") ? getenv("F16CM_K") : "128");
        float *Ah = malloc(sizeof(float) * dim * kk), *Wh = malloc(sizeof(float) * dim * kk);
        float *C = malloc(sizeof(float) * dim * dim);
        uint16_t *A16 = malloc(sizeof(uint16_t) * dim * kk), *W16 = malloc(sizeof(uint16_t) * dim * kk);
        for (uint32_t r = 0; r < dim; r++)
            for (uint32_t c = 0; c < kk; c++) {
                Ah[r * kk + c] = (float)r * 0.25f + (float)c * 0.001f;
                Wh[r * kk + c] = (c == r) ? 1.0f : 0.0f;
                A16[r * kk + c] = f2h(Ah[r * kk + c]);
                W16[r * kk + c] = f2h(Wh[r * kk + c]);
            }
        wubumm_vk_buf_t *bA = wubumm_vk_buf_create(vk, sizeof(uint16_t) * dim * kk, 0);
        wubumm_vk_buf_t *bW = wubumm_vk_buf_create(vk, sizeof(uint16_t) * dim * kk, 0);
        wubumm_vk_buf_t *bC = wubumm_vk_buf_create(vk, sizeof(float) * dim * dim, 0);
        wubumm_vk_buf_upload(vk, bA, A16, sizeof(uint16_t) * dim * kk);
        wubumm_vk_buf_upload(vk, bW, W16, sizeof(uint16_t) * dim * kk);
        wubumm_vk_wait_uploads(vk);
        int rc = wubumm_vk_gemm_f16cm(vk, bC, bA, bW, dim, dim, kk);
        printf("debug rc=%d (expect 0)\n", rc);
        if (rc == 0) {
            wubumm_vk_buf_download(vk, bC, C, sizeof(float) * dim * dim);
            int wrong = 0;
            double worst = 0.0;
            for (uint32_t r = 0; r < dim; r++)
                for (uint32_t c = 0; c < dim; c++) {
                    double expect = (double)half2f(A16[r * kk + c]);   /* what the kernel actually had as input */
                    double e = fabs((double)C[r * dim + c] - expect);
                    if (e > 1e-2) wrong++;
                    if (e > worst) worst = e;
                }
            printf("debug identity: %d/%u wrong, worst abs %.4f\n", wrong, dim * dim, worst);
            printf("  C[0][0..3] = %.4f %.4f %.4f %.4f   (expect %.4f %.4f %.4f %.4f)\n",
                   C[0], C[1], C[2], C[3],
                   half2f(A16[0]), half2f(A16[1]), half2f(A16[2]), half2f(A16[3]));
        }
        return rc == 0 ? 0 : 1;
    }

    printf("shape: M=%u N=%u K=%u\n", M, N, K);

    uint16_t *A = malloc(sizeof(uint16_t) * (size_t)M * K);
    uint16_t *W = malloc(sizeof(uint16_t) * (size_t)N * K);
    float *C = malloc(sizeof(float) * (size_t)M * N);
    if (!A || !W || !C) { fprintf(stderr, "host alloc failed\n"); return 2; }
    uint32_t rs = 0x1234567u;
    for (size_t i = 0; i < (size_t)M * K; i++) {
        rs = rs * 1664525u + 1013904223u;
        A[i] = f2h(((float)(rs >> 8) / 16777216.0f) * 2.0f - 1.0f);
    }
    for (size_t i = 0; i < (size_t)N * K; i++) {
        rs = rs * 1664525u + 1013904223u;
        W[i] = f2h(((float)(rs >> 8) / 16777216.0f) * 2.0f - 1.0f);
    }

    wubumm_vk_buf_t *bA = wubumm_vk_buf_create(vk, sizeof(uint16_t) * (size_t)M * K, 0);
    wubumm_vk_buf_t *bW = wubumm_vk_buf_create(vk, sizeof(uint16_t) * (size_t)N * K, 0);
    wubumm_vk_buf_t *bC = wubumm_vk_buf_create(vk, sizeof(float) * (size_t)M * N, 0);
    if (!bA || !bW || !bC) { fprintf(stderr, "VRAM alloc failed\n"); return 2; }
    wubumm_vk_buf_upload(vk, bA, A, sizeof(uint16_t) * (size_t)M * K);
    wubumm_vk_buf_upload(vk, bW, W, sizeof(uint16_t) * (size_t)N * K);
    wubumm_vk_wait_uploads(vk);

    /* GEMM_V7=1 dispatches gemm_tiled_v7_shader through the generic path instead of the cooperative-matrix
     * wrapper. Same buffers, same tensors, same CPU reference - so a hang here is the shader, while success
     * here with a hang in the engine would be a call-site problem. */
    int rc;
    const char *v7 = getenv("GEMM_V7");
    if (v7 && atoi(v7)) {
        int sid = wubumm_vk_shader_id_by_name(vk, getenv("GEMM_KERNEL") ? getenv("GEMM_KERNEL")
                                                  : "gemm_tiled_v7_shader");
        printf("GEMM_V7: shader id=%d for '%s'\n", sid,
               getenv("GEMM_KERNEL") ? getenv("GEMM_KERNEL") : "gemm_tiled_v7_shader");
        if (sid <= 0) { printf("no such shader\n"); return 1; }
        uint32_t pr[6] = {(uint32_t)M, (uint32_t)N, (uint32_t)K, 0u, 0u, 0u};
        wubumm_vk_buf_t *bf[3] = {bA, bW, bC};
        rc = wubumm_vk_dispatch(vk, sid, bf, 3, pr, 6,
                                (uint32_t)((N + 127) / 128), (uint32_t)((M + 127) / 128), 1);
        printf("GEMM_V7: dispatch returned %d\n", rc);
    } else {
        rc = wubumm_vk_gemm_f16cm(vk, bC, bA, bW, M, N, K);
    }
    if (rc != 0) { printf("f16cm rc=%d (needs M%128 N%128 K%16)\n", rc); return 1; }
    wubumm_vk_buf_download(vk, bC, C, sizeof(float) * (size_t)M * N);

    const uint32_t rows[] = { 0, 1, 15, 16, 17, 31, 32, 33, 63, 64, M - 1 };
    const uint32_t cols[] = { 0, 1, 15, 16, 17, 31, 32, 63, 64, 127, N - 1 };
    double worst_rel = 0.0, cos_n = 0.0, cos_d = 0.0, cos_r = 0.0;
    int samples = 0, bad = 0;
    for (size_t ri = 0; ri < sizeof rows / sizeof rows[0]; ri++)
        for (size_t ci = 0; ci < sizeof cols / sizeof cols[0]; ci++) {
            uint32_t m = rows[ri], n = cols[ci];
            double ref = 0.0;
            for (uint32_t k = 0; k < K; k++)
                ref += (double)half2f(A[(size_t)m * K + k]) * (double)half2f(W[(size_t)n * K + k]);
            double got = (double)C[(size_t)m * N + n];
            double rel = fabs(got - ref) / (fabs(ref) + 1e-12);
            if (rel > worst_rel) worst_rel = rel;
            cos_n += got * ref; cos_d += got * got; cos_r += ref * ref;
            samples++;
            if (rel >= 1e-3) {
                bad++;
                if (bad <= 3) printf("  MISMATCH m=%u n=%u ref=%.6f got=%.6f rel=%.2e\n", m, n, ref, got, rel);
            }
        }
    double cos = cos_n / (sqrt(cos_d) * sqrt(cos_r) + 1e-30);
    printf("numeric: %d samples, %d bad, worst rel %.3e, cos %.9f\n", samples, bad, worst_rel, cos);
    printf("GATE %s\n", (bad == 0 && cos >= 0.999999) ? "PASS" : "FAIL");

    double best_new = 1e30, best_blob = 1e30;
    for (int r = 0; r < 3; r++) {
        double t0 = now_ms();
        if (wubumm_vk_gemm_f16cm(vk, bC, bA, bW, M, N, K) != 0) break;
        double dt = now_ms() - t0;
        if (dt < best_new) best_new = dt;
    }
    for (int r = 0; r < 3; r++) {
        double t0 = now_ms();
        if (wubumm_vk_gemm_coopmat_v6(vk, bC, bA, bW, M, N, K) != 0) { best_blob = -1.0; break; }
        double dt = now_ms() - t0;
        if (dt < best_blob) best_blob = dt;
    }
    double flops = 2.0 * M * N * (double)K;
    printf("source f16cm: %8.3f ms  %9.1f GFLOP/s\n", best_new, flops / best_new / 1e6);
    if (best_blob > 0.0)
        printf("blob  v6    : %8.3f ms  %9.1f GFLOP/s   source/blob %.3f (<1 = source faster)\n",
               best_blob, flops / best_blob / 1e6, best_new / best_blob);
    else
        printf("blob  v6    : unavailable for this shape\n");
    return bad == 0 ? 0 : 1;
}
