#include <stdlib.h>
/* gemv_int8_fast.c — Ultra-fast INT8×FP32 GEMV with INT32 accumulation.
 * 
 * Strategy: Process 8 INT8 weights at a time, compute partial INT32 sums,
 * then convert to FP32 once per output row. This avoids the expensive
 * INT8→FP32 conversion per element.
 *
 * For each output row r:
 *   acc_int32[c:c+8] = sum_k( W_int8[r,k+c:k+c+8] * x_fp32[k+c:k+c+8] )
 *   y[r] = horizontal_sum(acc_int32) * scale_w[r]
 *
 * Uses AVX2: _mm256_cvtepi8_epi32 → _mm256_i32gather_ps → _mm256_fmadd_ps
 * But gather is slow. Better: load x as INT32 (pre-quantized) or use FP32 load + FMA.
 *
 * Best approach for FP32 activations:
 *   Load 8 INT8 weights → convert to FP32 → FMA with FP32 activations
 *   This is what we already do. To go faster: quantize activations to INT8 too.
 *
 * For now, use the optimized FP32 path with 16-element unrolling.
 */
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

/* INT8 weights × FP32 activations → FP32 output with per-row scale */
void gemv_int8_f32_avx2(
    const int8_t *W, int rows, int cols,
    const float *x, const float *scale_w,
    float *y) {
    
    for (int r = 0; r < rows; r++) {
        const int8_t *wrow = W + (size_t)r * cols;
        
        __m256 sum0 = _mm256_setzero_ps();
        __m256 sum1 = _mm256_setzero_ps();
        
        int c = 0;
        /* Process 16 elements per iteration.
         * _mm_cvtepi8_epi32 reads low 8 bytes of 128-bit input → 8 INT32.
         * Two loads cover all 16 bytes without overlap. */
        for (; c + 15 < cols; c += 16) {
            __m128i w16 = _mm_loadu_si128((const __m128i*)(wrow + c));
            /* Low 8 bytes → 8 INT32 → 8 FP32, FMA with x[c..c+7] */
            sum0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w16)),
                                   _mm256_loadu_ps(x + c), sum0);
            /* High 8 bytes → 8 INT32 → 8 FP32, FMA with x[c+8..c+15] */
            sum1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w16, 8))),
                                   _mm256_loadu_ps(x + c + 8), sum1);
        }
        /* Sum the two accumulators */
        sum0 = _mm256_add_ps(sum0, sum1);
        
        /* Scalar tail */
        float acc = 0;
        for (; c < cols; c++) {
            acc += (float)(int32_t)wrow[c] * x[c];
        }
        
        /* Horizontal sum of AVX2 register */
        float tmp[8];
        _mm256_storeu_ps(tmp, sum0);
        for (int i = 0; i < 8; i++) acc += tmp[i];
        
        /* Apply per-row scale */
        y[r] = acc * scale_w[r];
    }
}

/* INT8×INT8 → INT32 dot product (for when both weights and activations are quantized)
 * This is the FASTEST path: pure integer arithmetic, no FP conversion.
 * 
 * Uses _mm256_maddubs_epi16 trick:
 *   - Zero-extend activation bytes to UINT8 (if signed, add 128 offset)
 *   - _mm256_maddubs_epi16 does: a[2i]*b[2i] + a[2i+1]*b[2i+1] → INT16
 *   - _mm256_madd_epi16 accumulates pairs of INT16 → INT32
 */
void gemv_int8_int8_avx2(
    const int8_t *W, int rows, int cols,
    const int8_t *x, float scale_product,
    float *y) {
    
    for (int r = 0; r < rows; r++) {
        const int8_t *wrow = W + (size_t)r * cols;
        
        __m256i acc32 = _mm256_setzero_si256();
        int c = 0;
        
        for (; c + 31 < cols; c += 32) {
            /* Load 32 INT8 weights and 32 INT8 activations */
            __m256i w32 = _mm256_loadu_si256((const __m256i*)(wrow + c));
            __m256i x32 = _mm256_loadu_si256((const __m256i*)(x + c));
            
            /* maddubs: multiply UINT8×SIGNED8 → INT16, then add pairs */
            /* We need to offset x by 128 to make it unsigned */
            __m256i x_offset = _mm256_add_epi8(x32, _mm256_set1_epi8(-128));  /* +128 wraps to -128 in int8! */
            /* Actually: to convert signed to unsigned, XOR with 0x80 */
            __m256i x_xor = _mm256_xor_si256(x32, _mm256_set1_epi8(0x80));
            
            /* maddubs: w[2i]*x[2i] + w[2i+1]*x[2i+1] for each pair → INT16 */
            __m256i prod16 = _mm256_maddubs_epi16(x_xor, w32);
            
            /* madd: prod16[2i]*1 + prod16[2i+1]*1 → INT32 */
            __m256i acc16 = _mm256_madd_epi16(prod16, _mm256_set1_epi16(1));
            
            /* Accumulate */
            acc32 = _mm256_add_epi32(acc32, acc16);
        }
        
        /* Horizontal sum of 8 INT32 */
        int32_t tmp[8];
        _mm256_storeu_si256((__m256i*)tmp, acc32);
        int32_t acc = 0;
        for (int i = 0; i < 8; i++) acc += tmp[i];
        
        /* Scalar tail */
        for (; c < cols; c++) {
            acc += (int32_t)wrow[c] * (int32_t)x[c];
        }
        
        /* Dequantize: y = acc * scale_product */
        y[r] = (float)acc * scale_product;
    }
}

/* Batched INT8 GEMM: C[N,M] = A[N,K] * B[M,K]^T where B is INT8 with per-row scales.
 * A: [N, K] FP32 activations (N tokens, K dims)
 * B: [M, K] INT8 weights (M output rows, K dims)
 * scale_b: [M] per-row scales
 * C: [N, M] FP32 output
 *
 * This is the fast path: processes all N tokens for each weight row,
 * amortizing the AVX2 overhead across tokens.
 */
void gemm_int8_f32_rowdot(
    const int8_t *B, const float *scale_b,
    const float *A, float *C,
    int M, int K, int N) {
    /* Token tiling. Without it every output row re-streams the whole activation matrix from DRAM: at
     * N=4096, K=5376 that is 88 MB per row x 7168 rows = 632 GB, and the bench shows the price --
     * 165 GFLOP/s at N=128 collapsing to 18.8 GFLOP/s at N=4096. Holding an 8 MB activation tile in L3
     * and sweeping all rows over it turns those repeated DRAM reads into L3 reads.
     *   tile bytes = NT * K * 4 <= 8 MiB, rounded to a multiple of 32 tokens. */
    int NT = (int)((8u << 20) / (size_t)(K > 0 ? K : 1) / 4u);
    NT -= NT % 32;
    if (NT < 32) NT = 32;
    if (NT > N) NT = N;

    for (int s0 = 0; s0 < N; s0 += NT) {
    const int s1 = (s0 + NT < N) ? s0 + NT : N;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++) {
        const int8_t *wrow = B + (size_t)r * K;
        float sc = scale_b[r];

        for (int s = s0; s < s1; s++) {
            const float *xrow = A + (size_t)s * K;
            int k = 0;
#ifdef __AVX2__
            __m256 sum0 = _mm256_setzero_ps();
            __m256 sum1 = _mm256_setzero_ps();
            __m256 sum2 = _mm256_setzero_ps();
            __m256 sum3 = _mm256_setzero_ps();
            for (; k + 31 < K; k += 32) {
                __m256i w32 = _mm256_loadu_si256((const __m256i*)(wrow + k));
                /* Extract low/high 128-bit lanes */
                __m128i w128_lo = _mm256_castsi256_si128(w32);
                __m128i w128_hi = _mm256_extracti128_si256(w32, 1);
                /* Sign-extend INT8 to INT32, then to FP32.
                 * _mm256_cvtepi8_epi32 reads low 8 bytes of 128-bit input.
                 * We process all 32 bytes: [0:7], [8:15], [16:23], [24:31] */
                __m256 wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w128_lo));
                __m256 wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w128_lo, 8)));
                __m256 wf2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w128_hi));
                __m256 wf3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w128_hi, 8)));
                sum0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(xrow + k), sum0);
                sum1 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(xrow + k + 8), sum1);
                sum2 = _mm256_fmadd_ps(wf2, _mm256_loadu_ps(xrow + k + 16), sum2);
                sum3 = _mm256_fmadd_ps(wf3, _mm256_loadu_ps(xrow + k + 24), sum3);
            }
            sum0 = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
            float tmp[8];
            _mm256_storeu_ps(tmp, sum0);
            double acc = 0;
            for (int i = 0; i < 8; i++) acc += tmp[i];
            for (; k < K; k++) acc += (float)(int32_t)wrow[k] * xrow[k];
            C[(size_t)s * M + r] = (float)acc * sc;
#else
            double acc = 0;
            for (; k < K; k++) acc += (float)(int32_t)wrow[k] * xrow[k];
            C[(size_t)s * M + r] = (float)acc * sc;
#endif
        }
    }
    }
}

/* Dispatch by inner dimension, decided by measurement (tools/bench_gemm_mr8.c, Ryzen 5 3600):
 *   K=5376   (q/k/v/out, ff gate+up)  mr8 209.6 GFLOP/s vs row-dot 163.6   -> mr8 wins, 1.28x
 *   K=14336  (ff down)               mr8 154.6 GFLOP/s vs row-dot 163.6   -> row-dot wins
 * N >= 256 matters as much as K: with few tokens the token loop has fewer iterations than threads, so
 * every 8-row block spawns a parallel region that does almost no work -- the 47-token smoke went from
 * 12.7 s to 45.3 s that way. Small N keeps the row-dot kernel.
 * H3_GEMM_ROW=1 forces the old kernel for A/B.
 */
int gemm_int8_f32_mr8(const int8_t *B, const float *scale_b, const float *A, float *C,
                      int M, int K, int N);
int gemm_q8_f32(const int8_t *B, const float *scale_b, const float *A, float *C, int M, int K, int N);

void gemm_int8_f32_batched(const int8_t *B, const float *scale_b, const float *A, float *C,
                           int M, int K, int N)
{
    /* Q8 activations (vpmaddubsw). Measured against the f32 path on this machine, gate cos vs f32 exact:
     *   M=5376  K=5376  159.7 -> 381.8 GFLOP/s (2.39x)  cos 0.9999643
     *   M=14336 K=5376  161.4 -> 464.5 GFLOP/s (2.88x)  cos 0.9999643
     *   M=5376  K=14336 154.8 -> 442.5 GFLOP/s (2.86x)  cos 0.9999843
     * Opt-in until the model-level parity gate has been re-run with it on (H3_GEMM_Q8=1). */
    const char *q8 = getenv("H3_GEMM_Q8");
    if (q8 && q8[0] && q8[0] != '0') {
        /* mode=mlp restricts the q8 path to the two feed-forward matrices. q/k/v/out feed the softmax,
         * where a 0.35% activation error becomes ~0.7% in score space before softmax amplifies it. */
        const char *mode = getenv("H3_GEMM_Q8_MODE");
        const int mlp_only = mode && (strcmp(mode, "mlp") == 0);
        if (!mlp_only || M == 14336 || K == 14336) {
            if (gemm_q8_f32(B, scale_b, A, C, M, K, N) == 0) return;
        }
    }

    const char *row = getenv("H3_GEMM_ROW");
    if (!(row && row[0] && row[0] != '0') && K <= 8192 && M >= 8 && N >= 256) {
        gemm_int8_f32_mr8(B, scale_b, A, C, M, K, N);
        return;
    }
    gemm_int8_f32_rowdot(B, scale_b, A, C, M, K, N);
}
