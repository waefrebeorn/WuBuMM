/* nn_ops.h -- the four numeric primitives every SANA gate needs. Header-only, no globals.
 *
 * All accumulation is double: at least as accurate as the reference's fp32 BLAS, so any mismatch
 * against the reference is a real difference rather than our own rounding.
 */
#ifndef WUBU_SANA_NN_OPS_H
#define WUBU_SANA_NN_OPS_H

#include <math.h>
#include <stddef.h>

/* Header-only helpers are compiled into every TU that includes this header, so a TU that needs only
 * some of them would otherwise emit -Wunused-function noise. The attribute says "unused here is fine". */
#if defined(__GNUC__)
#  define NN_MAYBE_UNUSED __attribute__((unused))
#else
#  define NN_MAYBE_UNUSED
#endif

/* out[r][o] = sum_i in[r][i] * w[o][i] (+ b[o]) ; w is (out_f x in_f), row-major.
 *
 * Token-blocked: each weight row is loaded once for NN_MB tokens instead of once per token. For the
 * MLP of this model (M=64, N=10240, K=2560) the naive token-outer loop streams 64*10240*2560*4 = 6.7 GB
 * of weights per call and is DRAM-bound, which is why it dominated every gate runtime.
 *
 * This is a traffic change, not a precision change: every output element still accumulates i ascending
 * in double, so the result is bit-identical to the token-outer form. NN_MB=4 is deliberate -- 8 is
 * faster on some shapes and slower on others with no rule predicting which, so the worst case wins.
 */
#define NN_MB 4

#if defined(__AVX2__)
#include <immintrin.h>
#endif

static NN_MAYBE_UNUSED void linear(const float *in, size_t rows, size_t in_f, const float *w, const float *b,
                   size_t out_f, float *out)
{
    size_t r0 = 0;
    for (; r0 + NN_MB <= rows; r0 += NN_MB) {
        const float *xp[NN_MB];
        for (int m = 0; m < NN_MB; ++m) xp[m] = in + (r0 + (size_t)m) * in_f;
        for (size_t o = 0; o < out_f; ++o) {
            const float *wr = w + o * in_f;
            const double bv = b ? (double)b[o] : 0.0;
#if defined(__AVX2__)
            /* Four tokens, one output each: one 256-bit lane per output. The accumulation order per
             * output is unchanged (i ascending, double), and mul+add are kept as SEPARATE intrinsics on
             * purpose -- contracting them into FMA changes the rounding and breaks bit-identity. */
            __m256d acc = _mm256_setzero_pd();
            for (size_t i = 0; i < in_f; ++i) {
                const __m256d xv = _mm256_set_pd((double)xp[3][i], (double)xp[2][i],
                                                 (double)xp[1][i], (double)xp[0][i]);
                const __m256d wv = _mm256_set1_pd((double)wr[i]);
                acc = _mm256_add_pd(acc, _mm256_mul_pd(xv, wv));
            }
            const __m256d res = _mm256_add_pd(acc, _mm256_set1_pd(bv));
            double lane[4];
            _mm256_storeu_pd(lane, res);
            for (int m = 0; m < NN_MB; ++m) out[(r0 + (size_t)m) * out_f + o] = (float)lane[m];
#else
            double acc[NN_MB];
            for (int m = 0; m < NN_MB; ++m) acc[m] = 0.0;
            for (size_t i = 0; i < in_f; ++i) {
                const double wv = (double)wr[i];
                for (int m = 0; m < NN_MB; ++m) acc[m] += (double)xp[m][i] * wv;
            }
            for (int m = 0; m < NN_MB; ++m) out[(r0 + (size_t)m) * out_f + o] = (float)(acc[m] + bv);
#endif
        }
    }
    for (size_t r = r0; r < rows; ++r) {          /* tail: fewer than NN_MB rows left */
        const float *x = in + r * in_f;
        for (size_t o = 0; o < out_f; ++o) {
            const float *wr = w + o * in_f;
            double acc = 0.0;
            for (size_t i = 0; i < in_f; ++i) acc += (double)x[i] * (double)wr[i];
            out[r * out_f + o] = (float)(acc + (b ? (double)b[o] : 0.0));
        }
    }
}

/* LayerNorm over one row, biased variance, no affine. */
static NN_MAYBE_UNUSED void ln_row(const float *x, size_t n, float eps, float *out)
{
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += (double)x[i];
    double mean = sum / (double)n;
    double var = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)x[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    double inv = 1.0 / sqrt(var + (double)eps);
    for (size_t i = 0; i < n; ++i) out[i] = (float)(((double)x[i] - mean) * inv);
}

/* RMSNorm over one row with an optional per-channel weight. */
static NN_MAYBE_UNUSED void rms_row(const float *x, const float *w, size_t n, float eps, float *out)
{
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    double inv = 1.0 / sqrt(ss / (double)n + (double)eps);
    for (size_t i = 0; i < n; ++i) {
        double v = (double)x[i] * inv;
        out[i] = (float)(w ? v * (double)w[i] : v);
    }
}

static NN_MAYBE_UNUSED double sigmoid_d(double z)
{
    return 1.0 / (1.0 + exp(-z));
}

/* SiLU, written so precision matches the reference's silu rather than rounding early. */
static NN_MAYBE_UNUSED double silu_d(double z)
{
    return z * sigmoid_d(z);
}

#endif /* WUBU_SANA_NN_OPS_H */
