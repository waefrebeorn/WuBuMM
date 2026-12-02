/* h3vk2_w35.h — W3A8 / W5A8 weight codec (comfy-kitchen AsymW4A8Int8Layout at 3/5 bits).
 *
 * ComfyUI v0.47.0 added 3- and 5-bit quantised weights (comfy-kitchen 0.2.42, `w3a8_int8` /
 * `w5a8_int8`). All bit widths share one storage contract (comfy_kitchen/backends/eager/
 * w4a8_int8.py, module docstring):
 *
 *   qdata is an int8 [N, K*bits/8] tensor of bit planes, row-major:
 *     4 bits: a K/2-byte nibble plane, even column = LOW nibble.
 *     6 bits: the nibble plane, then a K/4-byte 2-bit plane holding each code's TOP 2 bits.
 *     5 bits: the nibble plane, then a K/8-byte 1-bit plane holding each code's TOP bit.
 *     3 bits: a K/4-byte 2-bit plane holding each code's LOW 2 bits, then a K/8-byte 1-bit
 *             plane holding the TOP bit (code = low2 | top1 << 2).
 *
 *   codes -> levels: 3-bit indexes an 8-entry Lloyd-Max codebook, 4-bit a 16-entry one,
 *   5/6-bit are uniform with a mid-range zero point (code - 2^(bits-1)).
 *   level * s_rel[group] is rounded onto the INT8 grid (clamped +-127), then scaled by
 *   s_channel[channel] and ConvRot-unrotated (Hadamard-256, regular, normalized).
 *
 * The reference for every constant here is comfy-kitchen itself; tools/gen_w35_parity.py dumps
 * vectors from it and src/h3vk2_w35_parity.c gates this code against them.
 */
#ifndef H3VK2_W35_H
#define H3VK2_W35_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Storage byte width of one row of k weights at `bits` (k*bits/8). */
int64_t h3w35_row_bytes(int64_t k, int bits);

/* Recover `bits` from a stored row width: cols*8/k, rejected unless 3/4/5/6. */
int h3w35_bits_from_cols(int64_t k, int64_t cols);

/* float8 e4m3fn bit pattern -> float (per-group scales are stored in this dtype). */
float h3w35_fp8_e4m3(uint8_t b);

/* Unpack the bit planes of one [n, k] tensor into unsigned codes (n*k bytes). */
void h3w35_unpack_codes(const uint8_t *qdata, int64_t n, int64_t k, int bits, uint8_t *codes);

/* Decode [n, k] codes onto the INT8 grid: level(code) * s_rel, rounded, clamped to +-127. */
void h3w35_int8_grid(const uint8_t *qdata, int64_t n, int64_t k, int bits, int64_t group,
                     const uint8_t *s_rel, const float *codebook, int cb_levels, int8_t *q8);

/* Full dequant: INT8 grid * s_channel, then (optionally) ConvRot-unrotate groups of `convrot`.
 * out is [n, k] row-major float32; convrot must be 0 or a multiple of 256. */
void h3w35_dequant(const uint8_t *qdata, int64_t n, int64_t k, int bits, int64_t group,
                   const uint8_t *s_rel, const float *s_channel, const float *codebook,
                   int cb_levels, int convrot, float *out);

/* Internal consistency checks (plane packing, fp8 table, uniform zero point). */
int h3w35_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* H3VK2_W35_H */
