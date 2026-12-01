/* wubumm_h3_convrot.h — ComfyUI's "ConvRot" weight/activation rotation (Hadamard, group 256).
 *
 * ComfyUI ships H3 int8 weights as `int8_tensorwise` + `convrot` (vae/…_int8_convrot.safetensors and
 * the DiT checkpoint's own comfy_quant metadata both say `{"convrot":true,"convrot_groupsize":256}`).
 * The scheme, read out of comfy_kitchen (tensor/int8_utils.py, backends/eager/quantization.py):
 *
 *   H  = normalised REGULAR Hadamard of size 256 = kron(H4, H4, H4, H4) / 16
 *   H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]        (regular: row and column sums equal)
 *   W_rot = W.reshape(out, K/256, 256) @ H^T ; x_rot = x.reshape(K/256, 256) @ H
 *   q, s  = row-wise int8 of W_rot, s = max|row| / 127
 *
 * H is orthonormal and symmetric, so dot(q, x_rot) * s == dot(W, x) with the quantiser's error only:
 * the rotation spreads per-row outliers over 256 lanes before rounding. Measured on block 0 of the
 * local f16 checkpoint (tools/check_h3_convrot_gain.py): q/k/v relative error 1.0e-2 -> 2.1e-4
 * (a 50-63x gain, cos 0.9999999), the MLP projections 1.3-1.9x, worst-case cos 0.9998901 -> 0.9999701.
 *
 * This module is the C11 side of that contract: same H, same group size, deterministic order, so the
 * exporter and the engine agree by construction.
 */
#ifndef WUBUMM_H3_CONVROT_H
#define WUBUMM_H3_CONVROT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBUMM_H3_CONVROT_GROUP 256

/* Rotate `n` floats in place; `n` must be a positive multiple of 256.
 * Returns 0 on success, -1 if n is not a multiple of the group size. The transform is an involution,
 * so calling it twice restores the input (up to f32 rounding). */
int wubumm_h3_convrot_rotate(float *x, size_t n);

/* Same transform into a separate buffer (y may not overlap x). */
int wubumm_h3_convrot_rotate_into(const float *x, float *y, size_t n);

/* Fill a 256x256 normalised regular Hadamard matrix, row-major, if `out` is non-NULL.
 * Mainly for tests and for comparing against comfy_kitchen. */
void wubumm_h3_convrot_matrix(float *out256x256);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_H3_CONVROT_H */
