/* test_h3_linear.c — all three matmul kernels, across shapes the real run never hit.
 *
 * The real-data gate (L96) proved bf16 == blocked8 for ONE shape set on ONE set of weights. This
 * proves it for every combination of blocking boundary and tail the kernels can meet:
 *
 *   - M not a multiple of 8 (mb < 8 partial block), M = 1, M < 8, M = 76 (the real token count)
 *   - K not a multiple of 8 (the scalar tail inside each dot product), K = 1, K = 7
 *   - N = 1 (single output channel)
 *   - K smaller than the vector width, so the body loop never runs at all
 *
 * bf16 vs blocked8 must be BIT-IDENTICAL: widening is an exact shift and the FMA order is shared.
 * blocked8 vs naive must NOT be bit-identical (it reorders the sum) but must agree to ~1e-5
 * relative - that difference is exactly what the cosine gate exists to bound.
 *
 * Weights are generated AS bf16 and widened, so the f32 array the blocked8 kernel sees holds
 * precisely the values the bf16 kernel reconstructs. Generating random f32 instead would make the
 * comparison meaningless.
 *
 * CPU only.
 */
#include "../src/h3_linear.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0;

static void check(int cond, const char *what, int M, int N, int K) {
    if (!cond) { printf("  FAIL  %s  (M=%d N=%d K=%d)\n", what, M, N, K); fails++; }
}

static unsigned rng = 99991u;
static float frand(void) {
    rng = rng * 1664525u + 1013904223u;
    return (float)(rng >> 8) / 16777216.0f * 2.0f - 1.0f;
}
/* Realistic bf16 weights: a small f32 rounded to bf16 by truncating its low 16 mantissa bits.
 * Do NOT use raw random 16-bit patterns here - those decode to magnitudes up to 3e38 plus
 * NaN/Inf, where a "relative difference" between summation orders is not a meaningful number.
 * (Raw patterns are still fine for the bit-identity claim, which does not depend on magnitude.) */
static uint16_t brand(void) {
    const float f = frand() * 0.1f;
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static float widen(uint16_t h) {
    const uint32_t v = (uint32_t)h << 16;
    float f;
    memcpy(&f, &v, 4);
    return f;
}

int main(void) {
    const int Ms[] = { 1, 3, 8, 9, 16, 76 };
    const int Ns[] = { 1, 5, 64 };
    const int Ks[] = { 1, 7, 8, 16, 576 };
    const int nM = 6, nN = 3, nK = 5;

    printf("== h3_linear kernels ==\n");
    int exact_cases = 0, tolerance_cases = 0;

    for (int mi = 0; mi < nM; mi++)
    for (int ni = 0; ni < nN; ni++)
    for (int ki = 0; ki < nK; ki++) {
        const int M = Ms[mi], N = Ns[ni], K = Ks[ki];
        float *x = malloc((size_t)M * K * sizeof(float));
        uint16_t *wb = malloc((size_t)N * K * sizeof(uint16_t));
        float *wf = malloc((size_t)N * K * sizeof(float));
        float *o_naive = malloc((size_t)M * N * sizeof(float));
        float *o_block = malloc((size_t)M * N * sizeof(float));
        float *o_bf16 = malloc((size_t)M * N * sizeof(float));
        if (!x || !wb || !wf || !o_naive || !o_block || !o_bf16) { printf("oom\n"); return 1; }

        for (size_t i = 0; i < (size_t)M * K; i++) x[i] = frand();
        for (size_t i = 0; i < (size_t)N * K; i++) { wb[i] = brand(); wf[i] = widen(wb[i]); }

        h3_linear_naive(o_naive, x, wf, M, N, K);
        h3_linear_blocked8(o_block, x, wf, M, N, K);
        h3_linear_bf16(o_bf16, x, wb, M, N, K);

        /* the exact claim */
        int identical = memcmp(o_block, o_bf16, (size_t)M * N * sizeof(float)) == 0;
        check(identical, "blocked8 == bf16 bit-for-bit", M, N, K);
        if (identical) exact_cases++;

        /* the tolerance claim: reordering is real but bounded */
        double md = 0.0, mv = 0.0;
        for (int i = 0; i < M * N; i++) {
            const double d = fabs((double)o_naive[i] - (double)o_block[i]);
            if (d > md) md = d;
            if (fabs((double)o_naive[i]) > mv) mv = fabs((double)o_naive[i]);
        }
        const double rel = mv > 0 ? md / mv : 0.0;
        check(rel < 1e-4, "blocked8 within 1e-4 relative of naive", M, N, K);
        if (rel < 1e-4) tolerance_cases++;

        free(x); free(wb); free(wf); free(o_naive); free(o_block); free(o_bf16);
    }

    printf("  exact bit-identity: %d/%d shape combinations\n", exact_cases, nM * nN * nK);
    printf("  tolerance agreement: %d/%d shape combinations\n", tolerance_cases, nM * nN * nK);
    printf("\n%s (%d failure(s))\n", fails ? "RESULT: FAIL" : "RESULT: PASS", fails);
    return fails ? 1 : 0;
}
