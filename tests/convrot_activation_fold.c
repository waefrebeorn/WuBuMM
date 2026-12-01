/* tests/convrot_activation_fold.c — can the ConvRot inverse be folded onto the ACTIVATIONS instead of the weights?
 *
 * H3 stores INT8 weights already rotated: W = R(Wq), where R applies the 256-point butterfly along k to every row.
 * The current path un-rotates the weight matrix: dequant(Wq) -> R(Wq) -> GEMM, which costs a full 2-bytes-per-element
 * pass over a matrix with N rows (N = 28672 for fc1). If R is symmetric as an operator on the k axis, then
 *
 *     C = A * R(Wq)^T = R(A) * Wq^T
 *
 * and the rotate can be moved to the activations, which have M rows (M = tokens, ~128) instead of N. That is a factor
 * N/M less rotation work, and it lets the already-gated fused INT8 GEMM (gemm_i8_rb, 382 GFLOP/s) take unmodified
 * packed weights.
 *
 * This is the experiment that decides whether that rewrite is worth writing. It uses the CPU oracle
 * wubumm_convrot_group256 as the definition of R -- the same definition convrot_i8_f16.slang reproduces on the GPU --
 * and asserts both forms agree elementwise, in double, on random data.
 *
 *   build:  gcc -std=c11 -O2 -Isrc tests/convrot_activation_fold.c src/wubumm_convrot.c -lm -o build/convrot_fold
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubumm_convrot.h"

#define K 256
#define M 24
#define N 20

static unsigned long long rs = 0x243F6A8885A308D3ull;
static float fr(void) {
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return (float)((double)(rs >> 11) / 9007199254740992.0) * 2.0f - 1.0f;
}

int main(void) {
    float *A = malloc(sizeof(float) * M * K);
    float *Wq = malloc(sizeof(float) * N * K);
    float *Wr = malloc(sizeof(float) * N * K);
    float *Ar = malloc(sizeof(float) * M * K);
    float *C1 = malloc(sizeof(float) * M * N);   /* A * R(Wq)^T   -- weight-side rotate (current path) */
    float *C2 = malloc(sizeof(float) * M * N);   /* R(A) * Wq^T   -- activation-side fold (proposed)     */
    if (!A || !Wq || !Wr || !Ar || !C1 || !C2) return 2;

    for (int i = 0; i < M * K; i++) A[i] = fr();
    for (int i = 0; i < N * K; i++) Wq[i] = fr();
    memcpy(Wr, Wq, sizeof(float) * N * K);
    memcpy(Ar, A, sizeof(float) * M * K);
    wubumm_convrot_rotate_rows(Wr, N, K);
    wubumm_convrot_rotate_rows(Ar, M, K);

    /* double accumulators: the question is an identity, not a kernel's rounding */
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double s1 = 0.0, s2 = 0.0;
            for (int k = 0; k < K; k++) {
                s1 += (double)A[m * K + k] * (double)Wr[n * K + k];
                s2 += (double)Ar[m * K + k] * (double)Wq[n * K + k];
            }
            C1[m * N + n] = (float)s1;
            C2[m * N + n] = (float)s2;
        }

    double num = 0.0, den = 0.0, mx = 0.0;
    for (int i = 0; i < M * N; i++) {
        double d = (double)C2[i] - (double)C1[i];
        num += d * d; den += (double)C1[i] * (double)C1[i];
        if (fabs(d) > mx) mx = fabs(d);
    }
    double rel = den > 0 ? sqrt(num / den) : sqrt(num);
    printf("fold rel_L2 %.6e  max|d| %.6e  (M=%d N=%d K=%d)\n", rel, mx, M, N, K);

    /* Also report the scale actually involved, so "rel is tiny" cannot hide a tiny C */
    double rms = 0.0;
    for (int i = 0; i < M * N; i++) rms += (double)C1[i] * (double)C1[i];
    printf("C rms %.6e\n", sqrt(rms / (M * N)));
    printf("%s\n", rel < 1e-6 ? "FOLD HOLDS: R(A)*Wq^T == A*R(Wq)^T" : "FOLD FAILS: the transform is not symmetric on k");

    free(A); free(Wq); free(Wr); free(Ar); free(C1); free(C2);
    return rel < 1e-6 ? 0 : 1;
}
