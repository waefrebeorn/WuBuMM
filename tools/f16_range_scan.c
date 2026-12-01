/* f16_range_scan.c -- report how much of a raw f32 tensor falls outside the f16 representable set.
 *
 * This is the practical use of waefrebeorn/wubu-f16-bits for this engine: the GPU activation path casts
 * f32 -> f16 with a RAW cast (src/wubumm_vk2.c: wubumm_vk_f32_to_f16), and f16 spans only
 * [2^-24, 65504] with 11 significand bits. Values above the ceiling become inf; values below the floor
 * become zero; and inf in a residual stream becomes NaN on the next subtraction.
 *
 * Every threshold below is the one the header's own test suite proves:
 *   tests/f16_wide: "ceiling: overflow at |x| >= 65520", "underflow at |x| < 2^-25 -> 0",
 *   "max relative error 4.882812e-04".
 *
 * The conversion itself is done BY the library (wubu_f16_bits_from_f32) rather than by comparing
 * against constants, so the report cannot drift from the implementation it is describing.
 *
 * Usage: f16_range_scan <file.f32> [--skip N] [--stride S]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#include "wubu_f16_bits.h"

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <file.f32> [--skip N] [--stride S]\n", argv[0]); return 2; }
    long skip = 0, stride = 1;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--skip") && i + 1 < argc) skip = atol(argv[++i]);
        else if (!strcmp(argv[i], "--stride") && i + 1 < argc) stride = atol(argv[++i]);
    }
    if (stride < 1) stride = 1;

    FILE *f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
    if (fseek(f, 0, SEEK_END)) { fclose(f); return 1; }
    long size = ftell(f);
    fseek(f, (long)skip * (long)sizeof(float), SEEK_SET);

    long n = 0, nonfinite = 0, over = 0, under = 0, nan_payload = 0;
    double maxabs = 0.0, sum = 0.0, sumsq = 0.0;
    float first_over = 0.0f, first_under = 0.0f;
    long idx_first_over = -1, idx_first_under = -1;

    float v;
    while (fread(&v, sizeof v, 1, f) == 1) {
        if (n % stride == 0) {
            uint32_t bits; memcpy(&bits, &v, 4);
            const uint16_t h = wubu_f16_bits_from_f32(bits);   /* the library does the conversion */
            const int exp = (h >> 10) & 0x1F;
            const double a = fabs((double)v);
            if (a > maxabs) maxabs = a;
            sum += (double)v; sumsq += (double)v * (double)v;
            if (!isfinite((double)v)) nonfinite++;
            else if (exp == 0x1F) {          /* library saturated it to inf: outside the hole */
                over++;
                if (idx_first_over < 0) { idx_first_over = n; first_over = v; }
            } else if (exp == 0 && h != 0x0000u && h != 0x8000u) {
                /* subnormal: reachable, but only 11 - (24 - e) bits survive; flag the ones that are
                 * already below the smallest subnormal and therefore became signed zero. */
            }
            if (v != 0.0f && h == 0 && exp == 0) {
                under++;
                if (idx_first_under < 0) { idx_first_under = n; first_under = v; }
            }
            if (isnan((double)v)) nan_payload++;
        }
        n++;
    }
    fclose(f);

    long sampled = (n + stride - 1) / stride;
    double mean = sampled ? sum / (double)sampled : 0.0;
    double rms = sampled ? sqrt(sumsq / (double)sampled) : 0.0;

    printf("file      : %s  (%.1f MiB, %ld floats, sampled %ld, stride %ld)\n",
           argv[1], (double)size / 1048576.0, n, sampled, stride);
    printf("max |x|   : %.9g\n", maxabs);
    printf("mean / rms: %.6f / %.6f\n", mean, rms);
    printf("f16 ceiling 65504 : above=%ld (%.6f%%)", over, sampled ? 100.0 * (double)over / (double)sampled : 0.0);
    if (idx_first_over >= 0) printf("  first at index %ld = %.9g", idx_first_over, (double)first_over);
    printf("\n");
    printf("f16 floor 2^-24   : became-zero nonzero inputs=%ld (%.6f%%)", under,
           sampled ? 100.0 * (double)under / (double)sampled : 0.0);
    if (idx_first_under >= 0) printf("  first at index %ld = %.9g", idx_first_under, (double)first_under);
    printf("\n");
    printf("nonfinite inputs  : %ld   NaN inputs: %ld\n", nonfinite, nan_payload);

    /* Worst-case relative rounding the cast will apply, from the header's own guarantee. */
    printf("worst-case relative rounding error for in-range values: 2^-11 = %.6g\n", ldexp(1.0, -11));
    if (over) printf("VERDICT: this tensor WILL produce inf in an f16 cast (%ld values).\n", over);
    else if (under) printf("VERDICT: in range for f16; %ld values flush to zero but none overflow.\n", under);
    else printf("VERDICT: entirely representable in f16 (no overflow, no flush-to-zero).\n");
    return 0;
}
