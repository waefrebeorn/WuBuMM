/* h3vk2_f16.h — f32<->f16 conversion and the INT8 round-trip oracle.
 *
 * Extracted from h3vk2_safetensors_v2.c (4,015-line monolith) on 2026-11-29.
 * Self-contained: stdint only. Pure functions, no state.
 */
#ifndef H3VK2_F16_H
#define H3VK2_F16_H

#include <stdint.h>

/* f32 -> f16 with round-to-nearest-even (the H3_SIM_I8 oracle's rounding). */
uint16_t f2h(float f);

/* H3_SIM_I8 simulation: round-trip a f16 weight matrix through per-row symmetric INT8 and return
 * a NEW f16 buffer (caller owns it). Precision-identical to what the int8-on-the-wire path feeds the
 * GEMM, so end-to-end cosine can be measured before any shader or upload change exists. */
uint16_t *sim_i8_roundtrip_f16(const uint16_t *w, int rows, int cols);

#endif /* H3VK2_F16_H */
