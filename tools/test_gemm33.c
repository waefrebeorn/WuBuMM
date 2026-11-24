/* test_gemm33.c — isolate the engine's tiled GEMM (shader id 33) against a CPU
 * reference. If the GPU product matches A @ B^T on the real DiT shape, the GEMM
 * and its push constants are fine and the block-0 error is elsewhere; if it
 * doesn't, the shader/binding/offset is the bug.
 *
 * build: see build_gemmtest.bat (same flags as the engine)
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_vk2.h"

static float frnd(unsigned *s) {
    *s = *s * 1664525u + 1013904223u;
    return (float)((*s >> 8) & 0xFFFF) / 32768.0f - 1.0f;
}

int main(int argc, char **argv) {
    int M = argc > 1 ? atoi(argv[1]) : 64;
    int N = argc > 2 ? atoi(argv[2]) : 64;
    int K = argc > 3 ? atoi(argv[3]) : 5376;
    fprintf(stderr, "GEMM test M=%d N=%d K=%d\n", M, N, K);

    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "no vk ctx\n"); return 1; }

    size_t ab = (size_t)M * K * sizeof(float);
    size_t bb = (size_t)N * K * sizeof(float);
    size_t cb = (size_t)M * N * sizeof(float);
    float *A = malloc(ab), *B = malloc(bb), *C = calloc(M * N, sizeof(float));
    unsigned s = 12345u;
    for (size_t i = 0; i < (size_t)M * K; i++) A[i] = frnd(&s) * 0.1f;
    for (size_t i = 0; i < (size_t)N * K; i++) B[i] = frnd(&s) * 0.1f;

    wubumm_vk_buf_t *ga = wubumm_vk_buf_create(vk, ab, 0);
    wubumm_vk_buf_t *gb = wubumm_vk_buf_create(vk, bb, 0);
    wubumm_vk_buf_t *gc = wubumm_vk_buf_create(vk, cb, 0);
    wubumm_vk_buf_upload(vk, ga, A, ab);
    wubumm_vk_buf_upload(vk, gb, B, bb);
    wubumm_vk_buf_t *zero = calloc(1, cb);
    wubumm_vk_buf_upload(vk, gc, zero, cb);
    free(zero);

    uint32_t p[] = {(uint32_t)M, (uint32_t)N, (uint32_t)K, 0, 0, 0};
    wubumm_vk_buf_t *bufs[] = {ga, gb, gc};
    int rc = wubumm_vk_dispatch(vk, 33, bufs, 3, p, 6, (N + 63) / 64, (M + 63) / 64, 1);
    fprintf(stderr, "dispatch rc=%d\n", rc);
    wubumm_vk_buf_download(vk, gc, C, cb);

    /* CPU reference on a subset (full M*N*K is slow in scalar C) */
    int rows = M < 8 ? M : 8;
    double num = 0, d1 = 0, d2 = 0;
    float maxerr = 0;
    for (int m = 0; m < rows; m++) {
        for (int n = 0; n < N; n++) {
            float acc = 0;
            for (int k = 0; k < K; k++) acc += A[(size_t)m * K + k] * B[(size_t)n * K + k];
            float e = C[(size_t)m * N + n];
            num += (double)acc * e; d1 += (double)acc * acc; d2 += (double)e * e;
            if (fabsf(acc - e) > maxerr) maxerr = fabsf(acc - e);
        }
    }
    double cos = num / sqrt(d1 * d2);
    double rms_ref = sqrt(d1 / (rows * (double)N)), rms_gpu = sqrt(d2 / (rows * (double)N));
    printf("rows=%d cos=%.8f rms_ref=%.6f rms_gpu=%.6f ratio=%.4f maxerr=%.6f\n",
           rows, cos, rms_ref, rms_gpu, rms_gpu / rms_ref, maxerr);
    return (cos > 0.9999 && fabs(rms_gpu / rms_ref - 1.0) < 0.01) ? 0 : 2;
}
