/*
 * wubumm_nf4.h — NF4 (Normal Float 4) dequantization for WuBuMM.
 *
 * Self-contained C11 module. Implements the NF4 inverse-CDF lookup table
 * and a row dequantizer that unpacks packed 4-bit codes and applies a
 * per-tensor scale factor.
 *
 * Ripped from wubuwizard (wubu_dequant_nf4) into the WuBuMM native path.
 * NF4 is used by bitsandbytes (nf4 fp4) and MiniMax-H3-NF4 checkpoints.
 */
#ifndef WUBUMM_NF4_H
#define WUBUMM_NF4_H

#ifdef __cplusplus
extern "C" {
#endif

/* Dequantize n packed NF4 codes (2 per byte, high nibble first) into out[].
 * Applies a single per-tensor scale multiply. */
void wubumm_nf4_dequantize_row(const unsigned char *src, float *out,
                               float scale, long n);

/* Number of bytes to hold n NF4 codes. */
long wubumm_nf4_row_bytes(long n);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_NF4_H */
