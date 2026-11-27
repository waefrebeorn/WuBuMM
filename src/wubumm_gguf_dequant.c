/*
 * wubumm_gguf_dequant.c — Q5_K_M and Q4_K_M dequantization for GGUF.
 *
 * Extends wubumm_gguf.c with the K-quants needed for Qwen3.5-0.8B.
 * Self-contained C11. No external deps beyond std C.
 *
 * Reference: ggml/src/ggml.c dequantize_block_q5_K / q4_K
 */
#include "wubumm_gguf_dequant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ---- FP16 decode ---- */
static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (h >> 15) & 1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f32;
    if (exp == 0) {
        if (mant == 0) f32 = sign << 31;
        else { exp = 1; while (!(mant & 0x400)) { mant <<= 1; exp--; }
               mant &= 0x3FF; f32 = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13); }
    } else if (exp == 31) {
        f32 = (sign << 31) | 0x7F800000 | (mant << 13);
    } else {
        f32 = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float result; memcpy(&result, &f32, 4); return result;
}

/*
 * Q5_K dequantize. Block = 256 elements, 144 bytes per block.
 *
 * Layout (ggml Q5_K):
 *   [0..1]   d     (fp16) — scale multiplier
 *   [2..3]   dmin  (fp16) — min multiplier
 *   [4..15]  scales[12] — 8 groups, each byte = {4-bit scale, 4-bit min}
 *            scales[0..7] for first 16 elements per group,
 *            scales[8..11] for second 16 elements (only first 4 used)
 *   [16..19] qh[4] — high 1 bit per value (256 bits = 4 bytes)
 *   [20..147] qs[128] — low 4 bits per value (256 * 4 = 1024 bits = 128 bytes)
 *
 * value[i] = d * (qh_bit[i] * 16 + qs_lo4[i]) - dmin * scale[i/32]
 */
void dequantize_q5_k(const uint8_t *src, float *dst, int n) {
    int blocks = n / 256;
    for (int b = 0; b < blocks; b++) {
        const uint8_t *block = src + (size_t)b * 144;
        float d_f  = fp16_to_fp32((uint16_t)(block[0] | (block[1] << 8)));
        float dmin_f = fp16_to_fp32((uint16_t)(block[2] | (block[3] << 8)));

        const uint8_t *scales = block + 4;   /* 12 bytes */
        const uint8_t *qh     = block + 16;  /* 4 bytes */
        const uint8_t *qs     = block + 20;  /* 128 bytes */

        for (int i = 0; i < 256; i++) {
            int is = i / 32;          /* group 0..7 */
            int ih = (i % 32) / 16;   /* 0 or 1 (first/second half of group) */
            uint8_t sm_byte = scales[is + ih * 8];
            float scale_val = (float)(sm_byte >> 4);

            /* High bit from qh */
            int bh = (qh[i / 8] >> (i % 8)) & 1;

            /* Low 4 bits from qs (packed 2 per byte) */
            uint8_t qs_byte = qs[i / 2];
            uint8_t lo4 = (i % 2 == 0) ? (qs_byte & 0xF) : (qs_byte >> 4);

            dst[b * 256 + i] = d_f * (float)(bh * 16 + lo4) - dmin_f * scale_val;
        }
    }
}

/*
 * Q4_K dequantize. Block = 256 elements, 144 bytes per block.
 *
 * Layout (ggml Q4_K):
 *   [0..1]   d     (fp16)
 *   [2..3]   dmin  (fp16)
 *   [4..15]  scales[12] — 8 groups, each byte = {4-bit scale, 4-bit min}
 *   [16..143] qs[128] — low 4 bits per value (256 * 4 = 1024 bits = 128 bytes)
 *            high bit is 0 (implicit for Q4)
 *
 * value[i] = d * qs_lo4[i] - dmin * (scales[is + ih*8] & 0xF)
 */
void dequantize_q4_k(const uint8_t *src, float *dst, int n) {
    int blocks = n / 256;
    for (int b = 0; b < blocks; b++) {
        const uint8_t *block = src + (size_t)b * 144;
        float d_f    = fp16_to_fp32((uint16_t)(block[0] | (block[1] << 8)));
        float dmin_f = fp16_to_fp32((uint16_t)(block[2] | (block[3] << 8)));

        const uint8_t *scales = block + 4;   /* 12 bytes */
        const uint8_t *qs     = block + 16;  /* 128 bytes (256 * 4 bits) */

        for (int i = 0; i < 256; i++) {
            int is = i / 32;
            int ih = (i % 32) / 16;
            uint8_t sm_byte = scales[is + ih * 8];
            float min_val = (float)(sm_byte & 0xF);

            /* 4-bit value, packed 2 per byte */
            uint8_t qs_byte = qs[i / 2];
            uint8_t lo4 = (i % 2 == 0) ? (qs_byte & 0xF) : (qs_byte >> 4);

            dst[b * 256 + i] = d_f * (float)lo4 - dmin_f * min_val;
        }
    }
}
