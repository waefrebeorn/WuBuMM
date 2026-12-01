/* tools/bench_fold_real.c — the folded ConvRot path, end to end on the GPU, against shipped INT8 weights.
 *
 * Composition under test (this is the production candidate):
 *
 *     A'      = R(A)                     CPU, M rows (tokens), f32
 *     C_gpu   = gemm_i8_rb(A', Wq_int8, scale)      GPU: fused dequant, no f16 materialisation
 *     C_ref   = A * dequant(R(Wq))^T                CPU, double accumulation
 *
 * C_ref is the current path: rotate every weight row, dequantise, multiply. If C_gpu matches C_ref the fold and the
 * fused kernel are both right, and the weight-side rotation can be deleted from the hot path.
 *
 * usage: bench_fold_real <weights.safetensors> <weight_tensor> <scale_tensor> [rows] [act_rows]
 * Geometry and tensor names come from the file and argv. Nothing is hardcoded.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "wubumm_convrot.h"
#include "wubumm_safetensors.h"
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"

static unsigned long long rs = 0x9E3779B97F4A7C15ull;
static float fr(void) {
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return (float)((double)(rs >> 11) / 9007199254740992.0) * 2.0f - 1.0f;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <weights.safetensors> <weight_tensor> <scale_tensor> [rows] [act_rows]\n", argv[0]);
        return 2;
    }
    int N = argc > 4 ? atoi(argv[4]) : 128;
    int M = argc > 5 ? atoi(argv[5]) : 8;

    wubumm_st_t *st = wubumm_st_open(argv[1]);
    if (!st) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
    const st_tensor_info_t *wi = wubumm_st_find(st, argv[2]);
    if (!wi || wi->ndim != 2) { fprintf(stderr, "weight tensor missing or not 2-D\n"); return 2; }
    int64_t rows_total = wi->shape[0], K = wi->shape[1];
    if (N > rows_total) N = (int)rows_total;
    if (K % 4 != 0) { fprintf(stderr, "K=%lld must be divisible by 4 (int8 packing)\n", (long long)K); return 2; }

    const int8_t *wq = (const int8_t *)wubumm_st_get_raw(st, argv[2], ST_DTYPE_I8);
    const float *scale = (const float *)wubumm_st_get_raw(st, argv[3], ST_DTYPE_F32);
    if (!wq || !scale) { fprintf(stderr, "cannot read the weight/scale as I8/F32\n"); return 2; }

    printf("real INT8 ConvRot weights: %s  N=%d (of %lld)  K=%lld  M=%d\n", argv[2], N, (long long)rows_total,
           (long long)K, M);

    float *A  = malloc(sizeof(float) * (size_t)M * K);
    float *Ar = malloc(sizeof(float) * (size_t)M * K);
    float *wrow = malloc(sizeof(float) * K);
    if (!A || !Ar || !wrow) return 2;
    for (size_t i = 0; i < (size_t)M * K; i++) A[i] = fr();
    memcpy(Ar, A, sizeof(float) * (size_t)M * K);
    wubumm_convrot_rotate_rows(Ar, M, K);

    /* pack the chosen rows: low byte of each uint32 is k%4==0, matching gemm_i8_rb's contract */
    uint32_t *packed = calloc(((size_t)N * K + 3) / 4, sizeof(uint32_t));
    if (!packed) return 2;
    for (int n = 0; n < N; n++)
        for (int64_t k = 0; k < K; k++)
            packed[((size_t)n * K + k) / 4] |= (uint32_t)(uint8_t)wq[(size_t)n * K + k] << (8 * (k % 4));

    wubumm_gpu_t *gpu = wubumm_gpu_create();
    wubumm_vk_ctx_t *vk = wubumm_gpu_get_vk(gpu);
    if (!vk) { fprintf(stderr, "no vulkan context\n"); return 2; }

    wubumm_vk_buf_t *bA = wubumm_vk_buf_create(vk, sizeof(float) * (size_t)M * K, 1);
    wubumm_vk_buf_t *bB = wubumm_vk_buf_create(vk, sizeof(uint32_t) * ((size_t)N * K + 3) / 4, 1);
    wubumm_vk_buf_t *bS = wubumm_vk_buf_create(vk, sizeof(float) * N, 1);
    wubumm_vk_buf_t *bC = wubumm_vk_buf_create(vk, sizeof(float) * (size_t)M * N, 1);
    if (!bA || !bB || !bS || !bC) { fprintf(stderr, "buffer allocation failed\n"); return 2; }

    wubumm_vk_buf_upload(vk, bA, Ar, sizeof(float) * (size_t)M * K);
    wubumm_vk_buf_upload(vk, bB, packed, sizeof(uint32_t) * ((size_t)N * K + 3) / 4);
    wubumm_vk_buf_upload(vk, bS, scale, sizeof(float) * N);

    int rc = wubumm_vk_gemm_i8_rb(vk, bA, bB, bS, bC, (uint32_t)M, (uint32_t)N, (uint32_t)K);
    if (rc != 0) { fprintf(stderr, "gemm_i8_rb returned %d\n", rc); return 2; }
    wubumm_vk_wait_uploads(vk);

    float *Cgpu = malloc(sizeof(float) * (size_t)M * N);
    if (!Cgpu) return 2;
    wubumm_vk_buf_download(vk, bC, Cgpu, sizeof(float) * (size_t)M * N);

    /* reference: rotate each weight row, dequantise, multiply in double */
    double num = 0.0, den = 0.0, mx = 0.0;
    for (int n = 0; n < N; n++) {
        float s = scale[n];
        for (int64_t k = 0; k < K; k++) wrow[k] = (float)wq[(size_t)n * K + k] * s;
        wubumm_convrot_rotate_rows(wrow, 1, K);
        for (int m = 0; m < M; m++) {
            double ref = 0.0;
            for (int64_t k = 0; k < K; k++) ref += (double)A[(size_t)m * K + k] * (double)wrow[k];
            double got = (double)Cgpu[(size_t)m * N + n];
            double d = got - ref;
            num += d * d; den += ref * ref;
            if (fabs(d) > mx) mx = fabs(d);
        }
    }
    double rel = den > 0 ? sqrt(num / den) : sqrt(num);
    double rms = den > 0 ? sqrt(den / ((double)M * N)) : 0.0;
    printf("folded GPU path vs A*R(W)^T reference: rel_L2 %.6e  max|d| %.6e  rms(ref) %.6e\n", rel, mx, rms);
    printf("%s\n", rel < 1e-4 ? "GPU FOLD PATH MATCHES (int8 quantisation + f32 accumulation)"
                              : "GPU FOLD PATH DIVERGES");

    free(A); free(Ar); free(wrow); free(Cgpu); free(packed);
    wubumm_st_close(st);
    return rel < 1e-4 ? 0 : 1;
}
