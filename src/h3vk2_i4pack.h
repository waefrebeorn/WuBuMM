/* h3vk2_i4pack.h — int8 -> int4 group-packed weight conversion (host side).
 *
 * Bit-for-bit identical to tools/pack_i4.py:quant_rows(); see the .c for the contract.
 * G == 0 means one scale per output row (legacy per-row layout, NG == 1).
 * G must be a multiple of 32 and divide K, matching the GEMM kernel's k-tile.
 */
#ifndef H3VK2_I4PACK_H
#define H3VK2_I4PACK_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* out_packed: [N, K/2] bytes, LOW nibble = even column.
 * out_scale : [N, NG] floats, row-major, NG = G ? K/G : 1. */
void h3vk2_i4_pack(const int8_t *w, const float *row_scale,
                   int N, int K, int G,
                   uint8_t *out_packed, float *out_scale);

/* Exact inverse of the shader's read path. out: [N, K] floats. */
void h3vk2_i4_unpack(const uint8_t *packed, const float *scale,
                     int N, int K, int G, float *out);

#ifdef __cplusplus
}
#endif

#endif /* H3VK2_I4PACK_H */
