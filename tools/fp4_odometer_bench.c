/* fp4_odometer_bench.c - FP4 (E2M1) lane packing: endian proof + parallel decode speed.
 *
 * The user's proposal: 4 registers, 2 of them double-packed, so tiled loads run at full width,
 * with the block scale rolling forward like an odometer as k advances.
 *
 * Two things have to be true for that to work, and this tool tests both:
 *   1. LANE ORDER (endianness of nibbles) must be pinned and provable, or weights silently
 *      permute -- the classic silent-parity bug.
 *   2. The parallel decoder must beat scalar by a real factor, or the packing buys nothing.
 *
 * Format under test: element 2i = low nibble of byte i, element 2i+1 = high nibble.
 * Block scale: one fp32 per 32 elements, index = i/32 ("odometer" roll).
 *
 * usage: fp4_odometer_bench.exe [n_million]
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <immintrin.h>
#endif
#include <immintrin.h>

static const float E2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

static int q_e2m1(float x) {
    int sign = x < 0.0f;
    float a = fabsf(x), bd = fabsf(a - E2M1[0]);
    int best = 0;
    for (int i = 1; i < 8; i++) {
        float d = fabsf(a - E2M1[i]);
        if (d < bd) { bd = d; best = i; }
    }
    return best | (sign ? 8 : 0);
}

static double now_s(void) { return (double)clock() / (double)CLOCKS_PER_SEC; }

int main(int argc, char **argv) {
    int64_t N = (argc > 1 ? atol(argv[1]) : 4) * 1000000;
    N = (N / 64) * 64;
    int64_t nblk = N / 32;

    float *src = (float *)malloc((size_t)N * sizeof(float));
    uint8_t *packed = (uint8_t *)malloc((size_t)(N / 2));
    float *scales = (float *)malloc((size_t)nblk * sizeof(float));
    float *dec_s = (float *)malloc((size_t)N * sizeof(float));
    float *dec_v = (float *)malloc((size_t)N * sizeof(float));
    if (!src || !packed || !scales || !dec_s || !dec_v) { fprintf(stderr, "alloc\n"); return 1; }

    /* deterministic pseudo-random source, then quantise exactly as the packer does */
    uint32_t s = 12345u;
    for (int64_t i = 0; i < N; i++) {
        s = s * 1664525u + 1013904223u;
        src[i] = ((float)(s >> 8) / 16777216.0f - 0.5f) * 6.0f;
    }
    memset(packed, 0, (size_t)(N / 2));
    for (int64_t b = 0; b < nblk; b++) {
        float m = 0.0f;
        for (int i = 0; i < 32; i++) { float a = fabsf(src[b * 32 + i]); if (a > m) m = a; }
        float sc = (m > 0.0f) ? m / 6.0f : 1.0f;
        scales[b] = sc;
        for (int i = 0; i < 32; i++) {
            int code = q_e2m1(src[b * 32 + i] / sc);
            int64_t e = b * 32 + i;
            if (e & 1) packed[e >> 1] |= (uint8_t)((code & 0xF) << 4);
            else       packed[e >> 1] |= (uint8_t)(code & 0xF);
        }
    }

    /* ---- scalar decode ---- */
    double t0 = now_s();
    for (int64_t e = 0; e < N; e++) {
        int code = (e & 1) ? (packed[e >> 1] >> 4) : (packed[e >> 1] & 0xF);
        dec_s[e] = E2M1[code] * scales[e / 32];
    }
    double t_scalar = now_s() - t0;

    /* ---- AVX2 decode: 16 packed bytes = 32 nibbles = one 32-element block ----
       No gather: E2M1 doubled is an integer ({0,1,2,3,4,6,8,12}), so a 16-byte pshufb LUT
       decodes a nibble to int8 in one instruction, then we scale by s/2. Gather was measured
       slower than scalar on this CPU, which is why this path exists. */
    t0 = now_s();
    {
        const __m128i nib = _mm_set1_epi8(0x0F);
        const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
        for (int64_t b = 0; b < nblk; b++) {
            __m128i raw = _mm_loadu_si128((const __m128i *)(packed + b * 16));
            __m128i lo = _mm_and_si128(raw, nib);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), nib);
            __m128i c0 = _mm_unpacklo_epi8(lo, hi); /* elements 0..15 */
            __m128i c1 = _mm_unpackhi_epi8(lo, hi); /* elements 16..31 */
            __m256 hs = _mm256_set1_ps(scales[b] * 0.5f);
            for (int half = 0; half < 2; half++) {
                __m128i cv = half ? c1 : c0;
                __m128i q0 = _mm_shuffle_epi8(lut, cv);
                __m128i q1 = _mm_shuffle_epi8(lut, _mm_srli_si128(cv, 8));
                float *out = dec_v + b * 32 + half * 16;
                _mm256_storeu_ps(out, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), hs));
                _mm256_storeu_ps(out + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), hs));
            }
        }
    }
    double t_vec = now_s() - t0;

    /* ---- correctness: exact element-by-element match ---- */
    int64_t bad = 0;
    int shown = 0;
    for (int64_t e = 0; e < N; e++) {
        if (dec_s[e] != dec_v[e]) {
            if (shown < 6) {
                int code = (e & 1) ? (packed[e >> 1] >> 4) : (packed[e >> 1] & 0xF);
                printf("  MISMATCH e=%lld code=%d scale=%.9g scalar=%.9g vec=%.9g\n",
                       (long long)e, code, (double)scales[e / 32], (double)dec_s[e], (double)dec_v[e]);
                shown++;
            }
            bad++;
        }
    }

    /* ---- endian trap: what if nibble order is read the other way? ---- */
    int64_t bad_swapped = 0;
    for (int64_t e = 0; e < N; e++) {
        int code = (e & 1) ? (packed[e >> 1] & 0xF) : (packed[e >> 1] >> 4);
        if (E2M1[code] * scales[e / 32] != dec_s[e]) bad_swapped++;
    }

    printf("FP4 lane bench: %.2f M elements, %lld blocks of 32\n", (double)N / 1e6,
           (long long)nblk);
    printf("  scalar decode : %.3f s  -> %.1f Melem/s\n", t_scalar, (double)N / t_scalar / 1e6);
    printf("  AVX2 decode   : %.3f s  -> %.1f Melem/s\n", t_vec, (double)N / t_vec / 1e6);
    printf("  speedup       : %.2fx\n", t_scalar / t_vec);
    printf("  packed size   : %.1f MB for %.1f MB of fp32 (%.1fx)\n",
           (double)(N / 2) / 1e6, (double)N * 4 / 1e6, 8.0);
    printf("  LANE ORDER    : %lld mismatches with the defined order -> %s\n", (long long)bad,
           bad == 0 ? "PROVEN" : "BROKEN");
    printf("  swapped order : %lld elements differ -> endianness is load-bearing, must be pinned\n",
           (long long)bad_swapped);
    printf("  ODOMETER      : scale index = i/32, %lld rolls over %d elements\n",
           (long long)nblk, (int)N);
    free(src); free(packed); free(scales); free(dec_s); free(dec_v);
    return bad == 0 ? 0 : 1;
}
