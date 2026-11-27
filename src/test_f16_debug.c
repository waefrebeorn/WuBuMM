#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>

static inline float f16_to_f32(uint16_t bits) {
    uint32_t sign = bits >> 15;
    uint32_t exp = (bits >> 10) & 0x1F;
    uint32_t mant = bits & 0x3FF;
    float w;
    if (exp == 0) {
        w = (float)mant / 1024.0f * 6.1e-5f;
        if (bits == 0x0400) printf("    DEBUG: bits=0x0400, exp=0 path, mant=%u, w=%e\n", mant, w);
    } else if (exp == 31) {
        w = mant ? NAN : (sign ? -1e30f : 1e30f);
        if (bits == 0x0400) printf("    DEBUG: bits=0x0400, exp=31 path, mant=%u, w=%e\n", mant, w);
    } else {
        float p = powf(2.0f, (float)(exp - 15));
        w = (float)(mant + 1024) / 1024.0f * p;
        if (bits == 0x0400) printf("    DEBUG: bits=0x0400, normal path, exp=%u, mant=%u, p=%e, w=%e\n", exp, mant, p, w);
    }
    return sign ? -w : w;
}

int main() {
    // Test 0x0400 specifically
    uint16_t val = 0x0400;
    printf("0x%04X: sign=%u, exp=%u, mant=%u\n", val, val >> 15, (val >> 10) & 0x1F, val & 0x3FF);
    float v = f16_to_f32(val);
    printf("0x%04X -> %f (should be ~6.1e-5)\n", val, v);
    
    // Test fc1.bias first value
    FILE *f = fopen("build/h3_conditioning_weights/fc1.bias", "rb");
    if (!f) { printf("Cannot open\n"); return 1; }
    uint16_t buf[10];
    fread(buf, 2, 10, f);
    fclose(f);
    
    for (int i = 0; i < 10; i++) {
        uint16_t bits = buf[i];
        uint32_t sign = bits >> 15;
        uint32_t exp = (bits >> 10) & 0x1F;
        uint32_t mant = bits & 0x3FF;
        float v2 = f16_to_f32(bits);
        printf("  [%d] 0x%04X: sign=%u, exp=%u, mant=%u -> %f\n", i, bits, sign, exp, mant, v2);
    }
    
    return 0;
}
