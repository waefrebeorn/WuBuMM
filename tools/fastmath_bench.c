/* fastmath_bench.c -- prove the fastmath tables are exact where they claim to be
 * and measure what they actually buy. Build:
 *   cl /O2 /std:c11 /arch:AVX2 tools\fastmath_bench.c src\wubumm_fastmath.c /Fe:build\fastmath_bench.exe
 */
#include "../src/wubumm_fastmath.h"

#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* reference f16 -> f32, straight from the safetensors loader */
static float ref_f16(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f32;
    if (exp != 0 && exp != 31)      f32 = sign | ((exp + 112u) << 23) | (mant << 13);
    else if (exp == 31)             f32 = sign | 0x7F800000u | (mant << 13);
    else if (mant == 0)             f32 = sign;
    else {
        int e = 0;
        while (!(mant & 0x400)) { mant <<= 1; e++; }
        mant &= 0x3FF;
        f32 = sign | ((uint32_t)(113 - e) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &f32, 4); return f;
}

int main(int argc, char **argv) {
    const char *cache = argc > 1 ? argv[1] : "build/fastmath.cache";
    double t0 = now_s();
    wfm_ctx *c = wfm_create(cache);
    double t_build = now_s() - t0;
    if (!c) { printf("FAIL: wfm_create\n"); return 1; }
    printf("tables: %s in %.1f ms (cache %s)\n",
           wfm_tables_from_disk(c) ? "loaded from disk" : "built in RAM",
           t_build * 1000.0, cache);
    wfm_destroy(c);

    /* second create must hit the disk cache */
    t0 = now_s();
    c = wfm_create(cache);
    double t_cached = now_s() - t0;
    printf("reload: %.1f ms, from_disk=%d\n", t_cached * 1000.0, wfm_tables_from_disk(c));

    /* ── exactness: every f16 bit pattern, compared as bits ── */
    const float *lut = wfm_f16_table(c);
    int bad = 0;
    for (int i = 0; i < 65536; i++) {
        float a = lut[i], b = ref_f16((uint16_t)i);
        uint32_t ua, ub;
        memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
        if (ua != ub) { if (bad < 3) printf("  MISMATCH %04x: %08x vs %08x\n", i, ua, ub); bad++; }
    }
    printf("f16 LUT exact over all 65536 patterns: %s (%d mismatches)\n", bad ? "NO" : "YES", bad);

    /* ── accuracy of the interpolated functions ── */
    double max_sin = 0, max_exp = 0, sum_sin = 0, sum_exp = 0;
    int n = 200000;
    for (int i = 0; i < n; i++) {
        float x = -20.0f + 40.0f * (float)i / (float)n;
        double e = fabs((double)wfm_sinf(c, x) - (double)sinf(x));
        if (e > max_sin) max_sin = e;
        sum_sin += e;
        float y = -12.0f + 24.0f * (float)i / (float)n;
        double re = fabs(((double)wfm_expf(c, y) - (double)expf(y)) / (double)expf(y));
        if (re > max_exp) max_exp = re;
        sum_exp += re;
    }
    printf("sinf  max abs err %.3e  mean %.3e\n", max_sin, sum_sin / n);
    printf("expf  max rel err %.3e  mean %.3e\n", max_exp, sum_exp / n);

    /* ── throughput: f16->f32 gather vs per-element conversion ── */
    const size_t N = 200u * 1000u * 1000u;   /* 200M elements = one H3 block */
    uint16_t *src = (uint16_t *)malloc(N * 2);
    float *dst = (float *)malloc(N * 4);
    if (!src || !dst) { printf("FAIL: alloc\n"); return 1; }
    srand(12345);
    for (size_t i = 0; i < N; i++) src[i] = (uint16_t)(rand() & 0xFFFF);

    t0 = now_s();
    for (size_t i = 0; i < N; i++) dst[i] = lut[src[i]];
    double t_lut = now_s() - t0;

    t0 = now_s();
    for (size_t i = 0; i < N; i++) dst[i] = ref_f16(src[i]);
    double t_scalar = now_s() - t0;

    t0 = now_s();
    for (size_t i = 0; i + 8 <= N; i += 8) {
        __m128i h = _mm_loadu_si128((const __m128i *)(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
    double t_f16c = now_s() - t0;

    printf("f16->f32 200M: scalar %.0f ms | LUT %.0f ms (%.1fx) | F16C %.0f ms (%.1fx)\n",
           t_scalar * 1000, t_lut * 1000, t_scalar / t_lut, t_f16c * 1000, t_scalar / t_f16c);

    /* ── throughput: sinf / expf ── */
    const size_t M = 20u * 1000u * 1000u;
    float *xs = (float *)malloc(M * 4);
    for (size_t i = 0; i < M; i++) xs[i] = -8.0f + 16.0f * (float)(i % 100000) / 100000.0f;

    t0 = now_s(); double acc1 = 0;
    for (size_t i = 0; i < M; i++) acc1 += sinf(xs[i]);
    double t_sin_libm = now_s() - t0;

    t0 = now_s(); double acc2 = 0;
    for (size_t i = 0; i < M; i++) acc2 += wfm_sinf(c, xs[i]);
    double t_sin_lut = now_s() - t0;

    t0 = now_s(); double acc3 = 0;
    for (size_t i = 0; i < M; i++) acc3 += expf(xs[i]);
    double t_exp_libm = now_s() - t0;

    t0 = now_s(); double acc4 = 0;
    for (size_t i = 0; i < M; i++) acc4 += wfm_expf(c, xs[i]);
    double t_exp_lut = now_s() - t0;

    printf("sinf 20M: libm %.0f ms | LUT %.0f ms (%.1fx)  [sum %.6f vs %.6f]\n",
           t_sin_libm * 1000, t_sin_lut * 1000, t_sin_libm / t_sin_lut, acc1, acc2);
    printf("expf 20M: libm %.0f ms | LUT %.0f ms (%.1fx)  [sum %.6f vs %.6f]\n",
           t_exp_libm * 1000, t_exp_lut * 1000, t_exp_libm / t_exp_lut, acc3, acc4);

    free(src); free(dst); free(xs);
    wfm_destroy(c);
    printf("VERDICT: tables %s\n", bad == 0 ? "EXACT where claimed" : "FAILED");
    return bad != 0;
}
