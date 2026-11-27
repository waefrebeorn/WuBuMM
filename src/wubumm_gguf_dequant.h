#ifndef WUBUMM_GGUF_DEQUANT_H
#define WUBUMM_GGUF_DEQUANT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Dequantize Q5_K (block of 256 elements, 144 bytes) to F32 */
void dequantize_q5_k(const uint8_t *src, float *dst, int n);

/* Dequantize Q4_K (block of 256 elements, 144 bytes) to F32 */
void dequantize_q4_k(const uint8_t *src, float *dst, int n);

#ifdef __cplusplus
}
#endif

#endif
