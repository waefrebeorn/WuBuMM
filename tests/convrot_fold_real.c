/* tests/convrot_fold_real.c — the activation-fold identity, on a real INT8 ConvRot weight matrix.
 *
 * tests/convrot_activation_fold.c proved R(A)*Wq^T == A*R(Wq)^T on random floats. This repeats it on the shipped
 * weights the VAE decoder actually uses: I8 rows with a per-row F32 scale, stored ConvRot-rotated.
 *
 *   C = A * dequant(R(Wq))^T          (current path: rotate the weight, N rows of it)
 *   C'= R(A) * dequant(Wq)^T          (proposed: rotate the activations, M rows of them)
 *
 * M is the token count (~128), N is the output width (16384 here), so the fold removes ~N/M of the rotation work and
 * lets the fused INT8 GEMM consume the packed weights directly.
 *
 * usage: convrot_fold_real <weights.safetensors> <weight_tensor> <scale_tensor> [rows] [act_rows]
 * Nothing about the geometry is hardcoded: rows and K come from the file.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubumm_convrot.h"
#include "wubumm_safetensors.h"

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
    int rows = argc > 4 ? atoi(argv[4]) : 64;
    int M    = argc > 5 ? atoi(argv[5]) : 8;

    wubumm_st_t *st = wubumm_st_open(argv[1]);
    if (!st) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }

    const st_tensor_info_t *wi = wubumm_st_find(st, argv[2]);
    const st_tensor_info_t *si = wubumm_st_find(st, argv[3]);
    if (!wi || !si) { fprintf(stderr, "tensor not found\n"); return 2; }
    if (wi->ndim != 2) { fprintf(stderr, "%s is not 2-D\n", argv[2]); return 2; }

    int64_t N = wi->shape[0], K = wi->shape[1];
    if (rows > N) rows = (int)N;
    if (K % 256) { fprintf(stderr, "K=%lld is not a multiple of 256; ConvRot groups are 256\n", (long long)K); return 2; }

    const int8_t *wq = (const int8_t *)wubumm_st_get_raw(st, argv[2], ST_DTYPE_I8);
    const float *scale = (const float *)wubumm_st_get_raw(st, argv[3], ST_DTYPE_F32);
    if (!wq || !scale) { fprintf(stderr, "cannot read tensors as I8/F32\n"); return 2; }

    printf("weight %s: N=%lld K=%lld, using %d rows, M=%d activations\n",
           argv[2], (long long)N, (long long)K, rows, M);

    float *A = malloc(sizeof(float) * (size_t)M * K);
    float *Ar = malloc(sizeof(float) * (size_t)M * K);
    float *w = malloc(sizeof(float) * K);       /* one dequantised weight row, rotated in place */
    float *C1 = calloc((size_t)M * rows, sizeof(float));
    float *C2 = calloc((size_t)M * rows, sizeof(float));
    if (!A || !Ar || !w || !C1 || !C2) return 2;

    for (size_t i = 0; i < (size_t)M * K; i++) A[i] = fr();
    memcpy(Ar, A, sizeof(float) * (size_t)M * K);
    wubumm_convrot_rotate_rows(Ar, M, K);          /* the fold: rotate the activations once */

    for (int n = 0; n < rows; n++) {
        const int8_t *row = wq + (size_t)n * K;
        float s = scale[n];
        for (int64_t k = 0; k < K; k++) w[k] = (float)row[k] * s;
        wubumm_convrot_rotate_rows(w, 1, K);       /* current path: rotate this weight row */
        for (int m = 0; m < M; m++) {
            double s1 = 0.0, s2 = 0.0;
            const float *am = A + (size_t)m * K;
            const float *arm = Ar + (size_t)m * K;
            const int8_t *raw = row;
            for (int64_t k = 0; k < K; k++) {
                s1 += (double)am[k] * (double)w[k];
                s2 += (double)arm[k] * ((double)raw[k] * (double)s);
            }
            C1[(size_t)m * rows + n] = (float)s1;
            C2[(size_t)m * rows + n] = (float)s2;
        }
    }

    double num = 0.0, den = 0.0, mx = 0.0;
    for (size_t i = 0; i < (size_t)M * rows; i++) {
        double d = (double)C2[i] - (double)C1[i];
        num += d * d; den += (double)C1[i] * (double)C1[i];
        if (fabs(d) > mx) mx = fabs(d);
    }
    double rel = den > 0 ? sqrt(num / den) : sqrt(num);
    printf("real-weight fold: rel_L2 %.6e  max|d| %.6e  rms(C) %.6e\n", rel, mx, sqrt(den / ((double)M * rows)));
    printf("%s\n", rel < 1e-6 ? "FOLD HOLDS on shipped INT8 ConvRot weights"
                              : "FOLD FAILS on shipped weights");

    free(A); free(Ar); free(w); free(C1); free(C2);
    wubumm_st_close(st);
    return rel < 1e-6 ? 0 : 1;
}
