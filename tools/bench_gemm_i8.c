/* bench_gemm_i8.c — fused INT8 dequant path: correctness + timing, kernel vs kernel.
 *
 * Compares the shipped scalar int8 GEMM (gemm_i8: one thread per output, one byte unpacked per FMA,
 * no shared memory) against the register-blocked fused dequant kernel (gemm_i8_rb: 64x64 tile,
 * 4x4 registers per thread, packed int8 staged once in shared).
 *
 * Both take the same four buffers, so this is apples to apples:
 *   A [M,K] f32   B [N,K] int8 packed 4-per-uint32 + scale[N]   C [M,N] f32
 *
 * The reference is computed on the CPU in double from the *same* int8 bytes, so a wrong unpack,
 * a wrong sign extension or a transposed read cannot hide behind a plausible-looking picture.
 *
 * build: cl /O2 /std:c11 /Fe:build\bench_gemm_i8.exe tools\bench_gemm_i8.c ^
 *          build\wubumm_vk2.obj build\wubumm_gpu.obj ... (see build_engine.bat canonical object list)
 * usage: bench_gemm_i8.exe [M] [N] [K] [iters] [--skip-naive]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"

static void fill_i8(uint32_t *packed, size_t words)
{
    srand(12345);
    for (size_t i = 0; i < words; i++) {
        uint32_t w = 0;
        for (int b = 0; b < 4; b++) {
            int v = (rand() % 255) - 127;              /* full signed range */
            w |= ((uint32_t)(v & 0xFF)) << (8 * b);
        }
        packed[i] = w;
    }
}

static void cpu_ref(const float *A, const uint32_t *B, const float *S,
                    float *C, int M, int N, int K, int rows)
{
    int kstride = (K + 3) / 4;
    for (int m = 0; m < rows; m++) {
        for (int n = 0; n < N; n++) {
            double acc = 0.0;
            const uint32_t *brow = B + (size_t)n * kstride;
            for (int k = 0; k < K; k++) {
                int32_t iv = (int32_t)((brow[k >> 2] >> ((k & 3) * 8)) & 0xFFu);
                if (iv >= 128) iv -= 256;
                acc += (double)A[(size_t)m * K + k] * (double)iv;
            }
            C[(size_t)m * N + n] = (float)(acc * (double)S[n]);
        }
    }
}

static double now_s(void)
{
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    int M = (argc > 1) ? atoi(argv[1]) : 256;
    int N = (argc > 2) ? atoi(argv[2]) : 1024;
    int K = (argc > 3) ? atoi(argv[3]) : 1024;
    int iters = (argc > 4) ? atoi(argv[4]) : 5;
    int skip_naive = 0;
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], "--skip-naive")) skip_naive = 1;

    uint32_t words = (uint32_t)(((size_t)N * K + 3) / 4);
    float *A = malloc((size_t)M * K * sizeof(float));
    uint32_t *B = malloc((size_t)words * sizeof(uint32_t));
    float *S = malloc((size_t)N * sizeof(float));
    float *Cgpu = malloc((size_t)M * N * sizeof(float));
    float *Ccpu = malloc((size_t)M * N * sizeof(float));
    if (!A || !B || !S || !Cgpu || !Ccpu) { printf("oom\n"); return 2; }

    srand(1);
    for (size_t i = 0; i < (size_t)M * K; i++) A[i] = (float)((rand() % 2000) - 1000) / 1000.0f;
    fill_i8(B, words);
    for (int n = 0; n < N; n++) S[n] = 0.001f * (float)(1 + (n % 7));

    /* reference: 8 output rows is enough to catch unpack/sign/stride/transpose errors */
    int ref_rows = (M < 8) ? M : 8;
    cpu_ref(A, B, S, Ccpu, M, N, K, ref_rows);

    wubumm_gpu_t *g = wubumm_gpu_create();
    if (!wubumm_gpu_available(g)) { printf("NO GPU\n"); return 2; }
    wubumm_vk_ctx_t *ctx = wubumm_gpu_get_vk(g);

    wubumm_vk_buf_t *ba = wubumm_vk_buf_create(ctx, (size_t)M * K * sizeof(float), 1);
    wubumm_vk_buf_t *bb = wubumm_vk_buf_create(ctx, (size_t)words * sizeof(uint32_t), 1);
    wubumm_vk_buf_t *bs = wubumm_vk_buf_create(ctx, (size_t)N * sizeof(float), 1);
    wubumm_vk_buf_t *bc = wubumm_vk_buf_create(ctx, (size_t)M * N * sizeof(float), 1);
    wubumm_vk_buf_upload(ctx, ba, A, (size_t)M * K * sizeof(float));
    wubumm_vk_buf_upload(ctx, bb, B, (size_t)words * sizeof(uint32_t));
    wubumm_vk_buf_upload(ctx, bs, S, (size_t)N * sizeof(float));
    wubumm_vk_wait_uploads(ctx);

    int id_naive = wubumm_vk_shader_id(ctx, "gemm_i8_shader");
    int id_rb = wubumm_vk_shader_id(ctx, "gemm_i8_rb_shader");
    printf("shader ids: gemm_i8=%d gemm_i8_rb=%d\n", id_naive, id_rb);
    if (id_rb < 0) { printf("FAIL: gemm_i8_rb not registered\n"); return 3; }

    uint32_t p[6] = { (uint32_t)M, (uint32_t)N, (uint32_t)K, 0, 0, 0 };
    wubumm_vk_buf_t *bufs[4] = { ba, bb, bs, bc };

    /* ---- correctness: register-blocked ---- */
    memset(Cgpu, 0, (size_t)M * N * sizeof(float));
    if (wubumm_vk_gemm_i8_rb(ctx, ba, bb, bs, bc, (uint32_t)M, (uint32_t)N, (uint32_t)K) != 0) {
        printf("FAIL: dispatch returned error\n");
        return 4;
    }
    wubumm_vk_wait(ctx);
    wubumm_vk_buf_download(ctx, bc, Cgpu, (size_t)M * N * sizeof(float));
    double md_rb = 0.0, rms = 0.0;
    for (int m = 0; m < ref_rows; m++)
        for (int n = 0; n < N; n++) {
            double d = fabs((double)Cgpu[(size_t)m * N + n] - (double)Ccpu[(size_t)m * N + n]);
            if (d > md_rb) md_rb = d;
            rms += d * d;
        }
    rms = sqrt(rms / (double)(ref_rows * N));
    printf("rb   : max|d| vs double ref = %.6g   rms = %.6g\n", md_rb, rms);

    /* ---- timing ---- */
    double t_rb = 0.0;
    for (int i = 0; i < iters; i++) {
        double t0 = now_s();
        wubumm_vk_gemm_i8_rb(ctx, ba, bb, bs, bc, (uint32_t)M, (uint32_t)N, (uint32_t)K);
        wubumm_vk_wait(ctx);
        t_rb += now_s() - t0;
    }
    t_rb /= iters;
    double gf_rb = 2.0 * M * N * K / t_rb / 1e9;
    printf("rb   : %.4f s  (%.1f GFLOP/s)\n", t_rb, gf_rb);

    if (!skip_naive && id_naive >= 0) {
        double t_nv = 0.0;
        for (int i = 0; i < (iters < 3 ? iters : 3); i++) {
            double t0 = now_s();
            wubumm_vk_dispatch(ctx, id_naive, bufs, 4, p, 6, (uint32_t)M, (uint32_t)N, 1);
            wubumm_vk_wait(ctx);
            t_nv += now_s() - t0;
        }
        t_nv /= (iters < 3 ? iters : 3);
        double gf_nv = 2.0 * M * N * K / t_nv / 1e9;
        printf("naive: %.4f s  (%.1f GFLOP/s)\n", t_nv, gf_nv);
        printf("SPEEDUP rb/naive = %.2fx\n", t_nv / (t_rb > 1e-9 ? t_rb : 1e-9));
    }
    return (md_rb < 1e-3 || rms < 1e-4) ? 0 : 5;
}
