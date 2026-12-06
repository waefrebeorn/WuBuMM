/* h3_q6k.h — Q6_K weight coding: 6.5625 bits/weight, 16-cell tiles with quantised scales.
 *
 * WHY THIS FORMAT. Naive int4 (4 bits + f32 scale per 64) measured cos 0.9942 on one GEMM and
 * 0.9779 through a whole MLP, because the loss is diffuse and compounds through SwiGLU+fc2.
 * Q6_K-shaped coding (value 6 bits, 16-cell tile, int8 tile scales, f16 super-scale) measured
 * 0.99983 per GEMM and 0.99926 through the MLP at 82% of int8's bytes. The authority is in the
 * SHAPE of the format, not in the value width alone.
 *
 * LAYOUT (documented, self-consistent, NOT byte-identical to llama.cpp's interleaved ql/qh):
 *   [ d : f16 ][ scales : 16 x i8 ][ q : 192 B = 256 six-bit two's-complement codes, LSB-first ]
 *   = 2 + 16 + 192 = 210 bytes per 256 weights = 6.5625 bits/weight.
 * We pack and unpack this ourselves, so the bit layout only has to be stable, not interchangeable.
 */
#ifndef H3_Q6K_H
#define H3_Q6K_H

#include <stddef.h>
#include <stdint.h>

#define H3_Q6K_QK    256      /* cells per block  */
#define H3_Q6K_TILE  16       /* cells per tile   */
#define H3_Q6K_BYTES 210      /* bytes per block  */

/* Pack exactly H3_Q6K_QK floats into one block. */
void h3_q6k_pack_block(const float *x, uint8_t out[H3_Q6K_BYTES]);
/* Inverse of the above. Exact except for the 6-bit value grid and the f16 super-scale. */
void h3_q6k_unpack_block(const uint8_t in[H3_Q6K_BYTES], float out[H3_Q6K_QK]);

/* Whole-tensor helpers. `n` must be a multiple of H3_Q6K_QK. */
void   h3_q6k_pack(const float *x, size_t n, uint8_t *out);
void   h3_q6k_unpack(const uint8_t *in, size_t n, float *out);
size_t h3_q6k_packed_bytes(size_t n_elems);

#endif /* H3_Q6K_H */
