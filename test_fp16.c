#include <stdio.h>
#include <stdint.h>
#include <string.h>

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = (h >> 15) & 1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f32;
    if (exp == 0) {
        if (mant == 0) f32 = sign << 31;
        else {
            exp = 1;
            while (!(mant & 0x400)) { mant <<= 1; exp--; }
            mant &= 0x3FF;
            f32 = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f32 = (sign << 31) | (0xFF << 23) | (mant << 13);
    } else {
        f32 = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &f32, 4); return f;
}

int main() {
    uint16_t vals[] = {0x9e86, 0xa5bd, 0x2205, 0x2472, 0x2750, 0x2279, 0x22a0, 0x279c};
    for (int i = 0; i < 8; i++) {
        float f = fp16_to_f32(vals[i]);
        printf("  0x%04x -> %.6f\n", vals[i], f);
    }
    return 0;
}
