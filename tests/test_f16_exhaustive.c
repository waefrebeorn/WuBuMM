/* test_f16_exhaustive.c — dump every one of the 65536 f16 bit patterns through each
 * conversion implementation in the tree, so they can be checked against IEEE.
 *
 * The point is the byte-pattern question: fp16 is a 16-bit WORD, so a conversion is a
 * bit-layout operation (sign/exponent/mantissa), not an endian one. Endianness only enters
 * if code reads or writes the two bytes separately; the bit layout is identical on x86,
 * ARM and every Vulkan/CUDA device. What this test catches is sign handling, subnormals,
 * inf/NaN and the f32-bit-reinterpret step - the places where a converter silently
 * produces a finite number where it should produce -inf.
 *
 * Prints: <pattern> <implA bits> <implB bits> <implC bits>  as 8-hex-digit f32 bit patterns.
 * build: cl /nologo /std:c11 /O2 test_f16_exhaustive.c
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

/* ---- A: src/h3_conditioning_bridge_v2.c, verbatim ---- */
static inline float A_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h & 0x7C00u) >> 10;
    uint32_t mant = h & 0x03FFu;
    uint32_t f32;
    if (exp == 0) {
        if (mant == 0) f32 = sign;
        else { exp = 1; while (!(mant & 0x0400u)) { mant <<= 1; exp--; } mant &= 0x03FFu;
               f32 = sign | ((exp + 127u - 15u) << 23) | (mant << 13); }
    } else if (exp == 31) {
        f32 = sign | 0x7F800000u | (mant << 13);
    } else {
        f32 = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float r; memcpy(&r, &f32, 4); return r;
}

/* ---- B: src/wubumm_clipproj_textenc.c, verbatim ---- */
static inline float B_bf16(uint16_t x) { uint32_t u = (uint32_t)x << 16; float f; memcpy(&f,&u,4); return f; }

/* ---- C: src/wubumm_clipproj_textenc.c fp16_to_fp32, verbatim ---- */
static inline float C_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h & 0x7C00) >> 10;
    uint32_t mant = h & 0x03FF;
    uint32_t f32;
    if (exp == 0) {
        if (mant == 0) f32 = sign;
        else { exp = 1; while (!(mant & 0x0400)) { mant <<= 1; exp--; } mant &= 0x03FF; f32 = sign | ((exp + 127 - 15) << 23) | (mant << 13); }
    } else if (exp == 31) {
        f32 = sign | 0x7F800000 | (mant << 13);
    } else {
        f32 = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float r; memcpy(&r, &f32, 4); return r;
}

static uint32_t bits_of(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

int main(void) {
    for (uint32_t p = 0; p < 65536u; p++) {
        printf("%04x %08x %08x %08x\n", p, bits_of(A_f16_to_f32((uint16_t)p)),
               bits_of(B_bf16((uint16_t)p)), bits_of(C_fp16_to_fp32((uint16_t)p)));
    }
    return 0;
}
