/*
 * wubumm_q2k.c — WuBuMM engine: native Q2_K quantized GEMM/GEMV.
 *
 * Operates directly on Q2_K blocks WITHOUT dequantizing to FP32.
 * This saves 12x memory bandwidth vs FP32 (84 bytes vs 1024 bytes per 256 weights).
 *
 * Q2_K block (84 bytes = 256 elements):
 *   scales[16]: 16 bytes, each byte = 2 x 4-bit (low=dl_scale, high=ml_scale)
 *   qs[64]    : 64 bytes = 256 x 2-bit, packed 4 per byte
 *   d         : FP16 global scale
 *   dmin      : FP16 global min
 *
 * Dequantize: w[i] = d * (scales[g] & 0xF) * q_val - dmin * (scales[g] >> 4)
 *   where g = i // 16, q_val = (qs[byte] >> (2*bit)) & 3
 *
 * Pure C11, self-contained.
 */
#include "wubumm_q2k.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

/* ---- helpers ---- */

static inline float fp16_to_fp32(uint16_t h) {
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

/* Dequantize a single Q2_K block to FP32 */
void wubumm_q2k_dequantize_block(const uint8_t *block, float *out) {
    const uint8_t *scales = block;       /* 16 bytes */
    const uint8_t *qs = block + 16;      /* 64 bytes */
    uint16_t d_raw = (uint16_t)(block[80] | (block[81] << 8));
    uint16_t dmin_raw = (uint16_t)(block[82] | (block[83] << 8));
    float d = fp16_to_fp32(d_raw);
    float dmin = fp16_to_fp32(dmin_raw);

    for (int group = 0; group < 16; group++) {
        uint8_t scale_byte = scales[group];
        float dl = d * (float)(scale_byte & 0xF);
        float ml = dmin * (float)(scale_byte >> 4);

        for (int i = 0; i < 16; i++) {
            int idx = group * 16 + i;
            int byte_idx = idx / 4;
            int bit_offset = (idx % 4) * 2;
            uint8_t q = (qs[byte_idx] >> bit_offset) & 3;
            out[idx] = dl * (float)q - ml;
        }
    }
}

/* ---- Native Q2_K GEMV: y[M] = W_q2k[M,K] * x[K] ---- */
void wubumm_q2k_gemv(const uint8_t *W_q2k, const float *x, float *y,
                     int M, int K) {
    if (!W_q2k || !x || !y || M <= 0 || K <= 0) return;
    int blocks_per_row = K / Q2K_QUANTS_PER_BLOCK;
    if (blocks_per_row * Q2K_QUANTS_PER_BLOCK != K) return;

    for (int m = 0; m < M; m++) {
        double acc = 0.0;
        const uint8_t *row = W_q2k + (size_t)m * blocks_per_row * Q2K_BLOCK_SIZE;

        for (int blk = 0; blk < blocks_per_row; blk++) {
            const uint8_t *block = row + (size_t)blk * Q2K_BLOCK_SIZE;
            const uint8_t *scales = block;
            const uint8_t *qs = block + 16;
            float d = fp16_to_fp32((uint16_t)(block[80] | (block[81] << 8)));
            float dmin = fp16_to_fp32((uint16_t)(block[82] | (block[83] << 8)));

            int base_k = blk * Q2K_QUANTS_PER_BLOCK;

            for (int group = 0; group < 16; group++) {
                uint8_t scale_byte = scales[group];
                float dl = d * (float)(scale_byte & 0xF);
                float ml = dmin * (float)(scale_byte >> 4);

                for (int i = 0; i < 16; i++) {
                    int idx = group * 16 + i;
                    int byte_idx = idx / 4;
                    int bit_offset = (idx % 4) * 2;
                    uint8_t q = (qs[byte_idx] >> bit_offset) & 3;
                    float w = dl * (float)q - ml;
                    acc += (double)w * (double)x[base_k + idx];
                }
            }
        }
        y[m] = (float)acc;
    }
}

/* ---- Native Q2_K GEMM: C[M,K_out] = A_q2k[M,N] * B[N,K_out] ---- */
void wubumm_q2k_gemm(const uint8_t *A_q2k, const float *B, float *C,
                     int M, int N, int K_out) {
    if (!A_q2k || !B || !C) return;
    int blocks_per_row = N / Q2K_QUANTS_PER_BLOCK;
    if (blocks_per_row * Q2K_QUANTS_PER_BLOCK != N) return;

    for (int m = 0; m < M; m++) {
        for (int k = 0; k < K_out; k++) {
            double acc = 0.0;
            const uint8_t *row = A_q2k + (size_t)m * blocks_per_row * Q2K_BLOCK_SIZE;

            for (int blk = 0; blk < blocks_per_row; blk++) {
                const uint8_t *block = row + (size_t)blk * Q2K_BLOCK_SIZE;
                const uint8_t *scales = block;
                const uint8_t *qs = block + 16;
                float d = fp16_to_fp32((uint16_t)(block[80] | (block[81] << 8)));
                float dmin = fp16_to_fp32((uint16_t)(block[82] | (block[83] << 8)));

                int base_n = blk * Q2K_QUANTS_PER_BLOCK;

                for (int group = 0; group < 16; group++) {
                    uint8_t scale_byte = scales[group];
                    float dl = d * (float)(scale_byte & 0xF);
                    float ml = dmin * (float)(scale_byte >> 4);

                    for (int i = 0; i < 16; i++) {
                        int idx = group * 16 + i;
                        int byte_idx = idx / 4;
                        int bit_offset = (idx % 4) * 2;
                        uint8_t q = (qs[byte_idx] >> bit_offset) & 3;
                        float w = dl * (float)q - ml;
                        acc += (double)w * (double)B[(base_n + idx) * K_out + k];
                    }
                }
            }
            C[m * K_out + k] = (float)acc;
        }
    }
}
