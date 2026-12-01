/* Compare the repo's former hand-rolled f32->f16 against wubu_f16_bits_from_f32.
 * CPU only. Exhaustive over every f16 midpoint (where the two rounding rules differ) plus a
 * sweep of normals.
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#include "wubu_f16_bits.h"

static uint16_t old_f2h(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) return (uint16_t)(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        return (uint16_t)(sign | (man >> (14 - exp)));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    man += 0x1000u;
    if (man & 0x800000u) { man = 0u; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (man >> 13));
}

static int is_finite_h(uint16_t h) { return ((h >> 10) & 0x1F) != 0x1F; }

int main(void) {
    long mid_cmp = 0, mid_diff = 0, norm_cmp = 0, norm_diff = 0;
    int shown = 0;

    /* 1. Every midpoint between adjacent finite, same-sign f16 values: that is exactly where
     *    round-half-away and round-half-to-even disagree. */
    for (uint32_t h = 0; h < 0x7BFFu; h++) {
        uint16_t a = (uint16_t)h, b = (uint16_t)(h + 1);
        if (!is_finite_h(a) || !is_finite_h(b)) continue;
        double v = ((double)wubu_f16_to_f32(a) + (double)wubu_f16_to_f32(b)) * 0.5;
        if (v == (double)wubu_f16_to_f32(a) || v == (double)wubu_f16_to_f32(b)) continue;
        float f = (float)v;
        uint32_t bits; memcpy(&bits, &f, 4);
        uint16_t o = old_f2h(f), n = wubu_f16_bits_from_f32(bits);
        for (int sgn = 0; sgn < 2; sgn++) {
            uint16_t oo = sgn ? (uint16_t)(o | 0x8000u) : o;
            uint16_t nn = sgn ? (uint16_t)(n | 0x8000u) : n;
            mid_cmp++;
            if (oo != nn) {
                mid_diff++;
                if (shown < 6) {
                    printf("  midpoint mismatch: f32 %.9g  old=0x%04X new=0x%04X (even mantissa %u)\n",
                           sgn ? -v : v, oo, nn, (unsigned)(nn & 1u));
                    shown++;
                }
                break;
            }
        }
    }

    /* 2. Sweep normals across the whole f16 range and beyond (overflow behaviour). */
    for (int i = -60000; i <= 70000; i += 7) {
        float f = (float)i * 1.0009765625f;
        uint32_t bits; memcpy(&bits, &f, 4);
        uint16_t o = old_f2h(f), n = wubu_f16_bits_from_f32(bits);
        norm_cmp++;
        if (o != n) norm_diff++;
    }

    printf("\nmidpoints compared %ld, differ %ld (%.4f%%)\n", mid_cmp, mid_diff,
           100.0 * (double)mid_diff / (double)(mid_cmp ? mid_cmp : 1));
    printf("normal sweep compared %ld, differ %ld\n", norm_cmp, norm_diff);
    printf("\nRepresentation limits as the header states them:\n");
    printf("  f16 max         0x7BFF = %.7g\n", (double)wubu_f16_to_f32(0x7BFF));
    printf("  overflow->inf   %.7g -> 0x%04X\n", 65520.0, wubu_f16_bits_from_f32(0x477FF000u));
    printf("  smallest subnormal 0x0001 = %.9g\n", (double)wubu_f16_to_f32(0x0001));
    return 0;
}
