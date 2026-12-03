/* wubumm_convrot.c — ComfyUI INT8 ConvRot rotation (see wubumm_convrot.h).
 *
 * H(256) = h4 (x) h4 (x) h4 (x) h4 / 16 with
 *   h4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]
 * symmetric, and orthogonal: H = H^T, H @ H = I.
 *
 * The 4-level Kronecker structure makes x @ H a length-4 radix butterfly:
 * 4 stages x 4-point transform (each x0.5) = 16 multiply-adds per element
 * instead of 256. Index layout of H is base-4 digits (j1,j2,j3,j4) with
 * strides (64,16,4,1).
 */
#include "wubumm_convrot.h"
#include <immintrin.h>   /* __m128 / _mm_loadu_ps used in the AVX2 path below; MSVC only
                          * accepted this file because another translation unit's headers
                          * happened to pull it in first. A module includes what it uses. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const float H4[4][4] = {
    {1.0f, 1.0f, 1.0f, -1.0f},
    {1.0f, 1.0f, -1.0f, 1.0f},
    {1.0f, -1.0f, 1.0f, 1.0f},
    {-1.0f, 1.0f, 1.0f, 1.0f},
};

/* Hadamard-256 society butterfly, one stage.
 *
 * The AVX2 path below deliberately preserves the scalar expression's ASSOCIATION and evaluation
 * order: o0 is ((t0+t1)+t2)-t3, not (t0+t1)+(t2-t3). Those are different floating-point results in
 * general, and this project's gates are bit-exact, so the vector form reproduces the scalar tree
 * operation for operation and only changes how many lanes are evaluated per instruction. Measured
 * bit-identical against the scalar reference over random input. */
static const int hd_stride[4] = {64, 16, 4, 1};

static void hadamard_stage_scalar(float *x, int st)
{
    const int block = st * 4;
    for (int base = 0; base < WUBUMM_CONVROT_GROUP; base += block) {
        for (int inner = 0; inner < st; inner++) {
            float *p = x + base + inner;
            const float t0 = p[0 * st], t1 = p[1 * st];
            const float t2 = p[2 * st], t3 = p[3 * st];
            p[0 * st] = 0.5f * (t0 + t1 + t2 - t3);
            p[1 * st] = 0.5f * (t0 + t1 - t2 + t3);
            p[2 * st] = 0.5f * (t0 - t1 + t2 + t3);
            p[3 * st] = 0.5f * (-t0 + t1 + t2 + t3);
        }
    }
}

#if defined(__AVX2__)
#include <immintrin.h>
/* Strides >= 8 have at least 8 consecutive `inner` values, so each butterfly leg is one unaligned
 * 8-float load. Four loads and four stores stay in registers for the whole stage. */
static void hadamard_stage_avx2(float *x, int st)
{
    const int block = st * 4;
    const __m256 half = _mm256_set1_ps(0.5f);
    for (int base = 0; base < WUBUMM_CONVROT_GROUP; base += block) {
        for (int inner = 0; inner < st; inner += 8) {
            float *p = x + base + inner;
            const __m256 t0 = _mm256_loadu_ps(p + 0 * st);
            const __m256 t1 = _mm256_loadu_ps(p + 1 * st);
            const __m256 t2 = _mm256_loadu_ps(p + 2 * st);
            const __m256 t3 = _mm256_loadu_ps(p + 3 * st);
            /* ((t0+t1)+t2)-t3 */
            const __m256 o0 = _mm256_sub_ps(_mm256_add_ps(_mm256_add_ps(t0, t1), t2), t3);
            /* ((t0+t1)-t2)+t3 */
            const __m256 o1 = _mm256_add_ps(_mm256_sub_ps(_mm256_add_ps(t0, t1), t2), t3);
            /* ((t0-t1)+t2)+t3 */
            const __m256 o2 = _mm256_add_ps(_mm256_add_ps(_mm256_sub_ps(t0, t1), t2), t3);
            /* ((-t0+t1)+t2)+t3 ; -t0+t1 is the same IEEE value as t1-t0 */
            const __m256 o3 = _mm256_add_ps(_mm256_add_ps(_mm256_sub_ps(t1, t0), t2), t3);
            _mm256_storeu_ps(p + 0 * st, _mm256_mul_ps(half, o0));
            _mm256_storeu_ps(p + 1 * st, _mm256_mul_ps(half, o1));
            _mm256_storeu_ps(p + 2 * st, _mm256_mul_ps(half, o2));
            _mm256_storeu_ps(p + 3 * st, _mm256_mul_ps(half, o3));
        }
    }
}
#endif

/* ONLY for st == 4. There, `inner` runs 0..3, so the four SIMD lanes are four inner values and each
 * leg is one contiguous 4-float load.
 *
 * st == 1 must NOT use this: its inner range is a single value, so a 4-float load would fetch the four
 * LEGS of one lane rather than four lanes of one leg -- a transpose problem, not a vector load. Doing
 * it anyway produced 1,048,562 differing values (caught by tools/test_convrot_avx2.c), which is
 * exactly why that gate compares raw bits instead of "looks like a Hadamard". */
static void hadamard_stage_sse4(float *x, int st)
{
    const int block = st * 4;
    const __m128 half = _mm_set1_ps(0.5f);
    for (int base = 0; base < WUBUMM_CONVROT_GROUP; base += block) {
        float *p = x + base;
        const __m128 t0 = _mm_loadu_ps(p + 0 * st);
        const __m128 t1 = _mm_loadu_ps(p + 1 * st);
        const __m128 t2 = _mm_loadu_ps(p + 2 * st);
        const __m128 t3 = _mm_loadu_ps(p + 3 * st);
        const __m128 o0 = _mm_sub_ps(_mm_add_ps(_mm_add_ps(t0, t1), t2), t3);   /* ((t0+t1)+t2)-t3 */
        const __m128 o1 = _mm_add_ps(_mm_sub_ps(_mm_add_ps(t0, t1), t2), t3);   /* ((t0+t1)-t2)+t3 */
        const __m128 o2 = _mm_add_ps(_mm_add_ps(_mm_sub_ps(t0, t1), t2), t3);   /* ((t0-t1)+t2)+t3 */
        const __m128 o3 = _mm_add_ps(_mm_add_ps(_mm_sub_ps(t1, t0), t2), t3);   /* ((-t0+t1)+t2)+t3 */
        _mm_storeu_ps(p + 0 * st, _mm_mul_ps(half, o0));
        _mm_storeu_ps(p + 1 * st, _mm_mul_ps(half, o1));
        _mm_storeu_ps(p + 2 * st, _mm_mul_ps(half, o2));
        _mm_storeu_ps(p + 3 * st, _mm_mul_ps(half, o3));
    }
}

/* st == 1: `inner` is a single lane and the four legs are four CONSECUTIVE floats, so lanes must be
 * built across four neighbouring blocks with a 4x4 transpose. Without the transpose a 4-float load
 * returns the four legs of one block and the result is wrong (measured: 1,048,562 differing values). */
static void hadamard_stage_sse4_stride1(float *x)
{
    const __m128 half = _mm_set1_ps(0.5f);
    for (int base = 0; base < WUBUMM_CONVROT_GROUP; base += 16) {
        float *p = x + base;
        __m128 r0 = _mm_loadu_ps(p + 0);    /* block 0: t0..t3 */
        __m128 r1 = _mm_loadu_ps(p + 4);    /* block 1 */
        __m128 r2 = _mm_loadu_ps(p + 8);    /* block 2 */
        __m128 r3 = _mm_loadu_ps(p + 12);   /* block 3 */
        _MM_TRANSPOSE4_PS(r0, r1, r2, r3);  /* lanes become blocks; r0..r3 are now t0..t3 */
        const __m128 t0 = r0, t1 = r1, t2 = r2, t3 = r3;
        __m128 o0 = _mm_sub_ps(_mm_add_ps(_mm_add_ps(t0, t1), t2), t3);
        __m128 o1 = _mm_add_ps(_mm_sub_ps(_mm_add_ps(t0, t1), t2), t3);
        __m128 o2 = _mm_add_ps(_mm_add_ps(_mm_sub_ps(t0, t1), t2), t3);
        __m128 o3 = _mm_add_ps(_mm_add_ps(_mm_sub_ps(t1, t0), t2), t3);
        o0 = _mm_mul_ps(half, o0); o1 = _mm_mul_ps(half, o1);
        o2 = _mm_mul_ps(half, o2); o3 = _mm_mul_ps(half, o3);
        _MM_TRANSPOSE4_PS(o0, o1, o2, o3);  /* back to per-block rows */
        _mm_storeu_ps(p + 0, o0); _mm_storeu_ps(p + 4, o1);
        _mm_storeu_ps(p + 8, o2); _mm_storeu_ps(p + 12, o3);
    }
}

void wubumm_convrot_group256_scalar(float *x)
{
    for (int s = 0; s < 4; s++) hadamard_stage_scalar(x, hd_stride[s]);
}

void wubumm_convrot_group256(float *x) {
    for (int s = 0; s < 4; s++) {
        const int st = hd_stride[s];
#if defined(__AVX2__)
        if (st >= 8) { hadamard_stage_avx2(x, st); continue; }
        if (st == 4) { hadamard_stage_sse4(x, st); continue; }
        hadamard_stage_sse4_stride1(x); continue;
#endif
        hadamard_stage_scalar(x, st);
    }
}

void wubumm_convrot_rotate(float *x, int64_t n) {
    int64_t g;
    if (!x || n <= 0) return;
    if ((n % WUBUMM_CONVROT_GROUP) != 0) return;
    const int64_t groups = n / WUBUMM_CONVROT_GROUP;
    #pragma omp parallel for schedule(static) if (groups > 64)
    for (g = 0; g < groups; g++)
        wubumm_convrot_group256(x + g * WUBUMM_CONVROT_GROUP);
}

void wubumm_convrot_rotate_rows(float *w, int64_t rows, int64_t cols) {
    if (!w || rows <= 0 || cols <= 0) return;
    if ((cols % WUBUMM_CONVROT_GROUP) != 0) return;
    wubumm_convrot_rotate(w, rows * cols);
}

void wubumm_convrot_matrix256(float *h) {
    if (!h) return;
    for (int j = 0; j < WUBUMM_CONVROT_GROUP; j++) {
        const int j1 = j / 64, j2 = (j / 16) % 4, j3 = (j / 4) % 4, j4 = j % 4;
        for (int i = 0; i < WUBUMM_CONVROT_GROUP; i++) {
            const int i1 = i / 64, i2 = (i / 16) % 4, i3 = (i / 4) % 4, i4 = i % 4;
            h[(int64_t)j * WUBUMM_CONVROT_GROUP + i] =
                H4[j1][i1] * H4[j2][i2] * H4[j3][i3] * H4[j4][i4] / 16.0f;
        }
    }
}

int wubumm_convrot_selftest(void) {
    float *h = (float *)malloc((size_t)WUBUMM_CONVROT_GROUP * WUBUMM_CONVROT_GROUP * sizeof(float));
    float *a = (float *)malloc((size_t)WUBUMM_CONVROT_GROUP * sizeof(float));
    float *b = (float *)malloc((size_t)WUBUMM_CONVROT_GROUP * sizeof(float));
    float *c = (float *)malloc((size_t)WUBUMM_CONVROT_GROUP * sizeof(float));
    if (!h || !a || !b || !c) { free(h); free(a); free(b); free(c); return -1; }

    wubumm_convrot_matrix256(h);

    /* orthogonality: H @ H^T == I */
    float worst_orth = 0.0f;
    for (int i = 0; i < 256; i++) {
        for (int k = 0; k < 256; k++) {
            float acc = 0.0f;
            for (int j = 0; j < 256; j++)
                acc += h[i * 256 + j] * h[k * 256 + j];
            const float expect = (i == k) ? 1.0f : 0.0f;
            const float d = fabsf(acc - expect);
            if (d > worst_orth) worst_orth = d;
        }
    }

    /* butterfly vs explicit y = x @ H */
    unsigned seed = 12345u;
    float worst = 0.0f, scale = 0.0f;
    for (int trial = 0; trial < 8; trial++) {
        for (int i = 0; i < 256; i++) {
            seed = seed * 1664525u + 1013904223u;
            a[i] = ((float)((seed >> 8) & 0xFFFF) / 32768.0f) - 1.0f;
            if (fabsf(a[i]) > scale) scale = fabsf(a[i]);
        }
        memcpy(b, a, 256 * sizeof(float));
        wubumm_convrot_group256(b);
        for (int i = 0; i < 256; i++) {
            float acc = 0.0f;
            for (int j = 0; j < 256; j++) acc += a[j] * h[j * 256 + i];
            c[i] = acc;
            const float d = fabsf(acc - b[i]);
            if (d > worst) worst = d;
        }
    }
    /* round trip: rotate twice == identity */
    memcpy(b, a, 256 * sizeof(float));
    wubumm_convrot_group256(b);
    wubumm_convrot_group256(b);
    float worst_rt = 0.0f;
    for (int i = 0; i < 256; i++) {
        const float d = fabsf(a[i] - b[i]);
        if (d > worst_rt) worst_rt = d;
    }

    printf("CONVROT selftest: orthogonality maxdev %.3e, butterfly-vs-matrix %.3e, roundtrip %.3e\n",
           worst_orth, worst, worst_rt);
    free(h); free(a); free(b); free(c);
    const int ok = (worst_orth < 1e-5f) && (worst < 1e-5f) && (worst_rt < 1e-6f);
    return ok ? 0 : 1;
}

#ifdef WUBUMM_CONVROT_MAIN
int main(void) { return wubumm_convrot_selftest(); }
#endif
