/* test_bf16_convert.c — exhaustive check of the SIMD bf16 -> f32 widening.
 *
 * bf16 is the high 16 bits of an f32, so widening is an exact bit shift. That means the correct
 * test is not a sample: it is ALL 65536 possible 16-bit patterns, compared bit-for-bit against a
 * scalar reference, including NaN/Inf payloads and denormals. If the SIMD path mishandled one
 * exponent or one sign bit, a statistical test could miss it; this cannot.
 *
 * Also covers tail counts 0..17 so the 8-wide remainder loop is exercised at every offset.
 *
 * CPU only, no device.
 */
#include "../src/wubumm_safetensors.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int fails = 0;

static void check(int cond, const char *what) {
    if (!cond) { printf("  FAIL  %s\n", what); fails++; }
}

/* the scalar reference: exactly what the engine did before the SIMD path */
static float ref_bf16(uint16_t h) {
    const uint32_t v = (uint32_t)h << 16;
    float f;
    memcpy(&f, &v, 4);
    return f;
}

int main(void) {
    printf("== bf16 -> f32 widening ==\n");

    /* exhaustive: every 16-bit pattern */
    {
        static uint16_t src[65536];
        static float got[65536];
        for (int i = 0; i < 65536; i++) src[i] = (uint16_t)i;
        wubumm_bf16_to_f32_bulk(src, got, 65536);
        int bad = 0;
        for (int i = 0; i < 65536; i++) {
            const float want = ref_bf16((uint16_t)i);
            if (memcmp(&got[i], &want, sizeof(float)) != 0) {
                if (bad < 3) printf("    mismatch at 0x%04X\n", i);
                bad++;
            }
        }
        printf("  exhaustive 65536 patterns: %d mismatch(es)\n", bad);
        check(bad == 0, "all 65536 bf16 patterns widen bit-exactly");
    }

    /* tails: 0..17 elements, so both the vector body and remainder run at every offset */
    {
        uint16_t src[32];
        float got[32];
        int bad = 0;
        for (int i = 0; i < 32; i++) src[i] = (uint16_t)(0x3F80u + (unsigned)i * 0x0101u);
        for (int n = 0; n <= 17; n++) {
            /* sentinel: bytes past n must stay untouched */
            for (int i = 0; i < 32; i++) got[i] = -12345.0f;
            wubumm_bf16_to_f32_bulk(src, got, n);
            for (int i = 0; i < n; i++) {
                const float want = ref_bf16(src[i]);
                if (memcmp(&got[i], &want, sizeof(float)) != 0) bad++;
            }
            for (int i = n; i < 32; i++) {
                if (got[i] != -12345.0f) bad++;   /* overrun would show here */
            }
        }
        check(bad == 0, "counts 0..17 exact and no write past the end");
    }

    /* spot-check the values that matter semantically */
    {
        uint16_t s[4] = { 0x3F80, 0xBF80, 0x0000, 0x7F80 }; /* 1.0, -1.0, 0.0, +inf */
        float g[4];
        wubumm_bf16_to_f32_bulk(s, g, 4);
        check(g[0] == 1.0f, "0x3F80 -> 1.0");
        check(g[1] == -1.0f, "0xBF80 -> -1.0");
        check(g[2] == 0.0f, "0x0000 -> 0.0");
        check(g[3] > 3.0e38f, "0x7F80 -> +inf");   /* portable: inf compares greater */
    }

    printf("\n%s (%d failure(s))\n", fails ? "RESULT: FAIL" : "RESULT: PASS", fails);
    return fails ? 1 : 0;
}
