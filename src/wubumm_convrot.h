/* wubumm_convrot.h — ComfyUI "INT8 ConvRot" weight rotation (Hadamard-256).
 *
 * Comfy-Org MiniMax-H3 repacks store the INT8 linears as ConvRot weights:
 *
 *   W_rot = (W_grouped @ H^T)      per row, per group of 256 input features
 *   scale = per-row absmax/127
 *   q     = round(W_rot / scale)
 *
 * At inference the kernel rotates the *activation* the same way
 * (x_rot = x_grouped @ H) so that x_rot . W_rot^T == x . W^T exactly.
 * Dequantizing these tensors as `q * scale` alone (no rotation) produces a
 * completely different linear map — that was the H3 mosaic bug.
 *
 * H is a normalized *regular* Hadamard matrix built as
 * h4 (x) h4 (x) h4 (x) h4 / 16, symmetric and orthogonal (H = H^T, H@H = I).
 *
 * Both directions below are therefore the same transform (H is symmetric):
 *   - rotate an activation vector in place before the GEMM, or
 *   - un-rotate a dequantized weight row (W = W_rot @ H).
 */
#ifndef WUBUMM_CONVROT_H
#define WUBUMM_CONVROT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Group size ComfyUI's convrot checkpoints use. */
#define WUBUMM_CONVROT_GROUP 256

/* In-place y = x @ H on one contiguous group of 256 values (H normalized). */
void wubumm_convrot_group256(float *x);

/* In-place rotation of `n` values (n must be a multiple of 256). */
void wubumm_convrot_rotate(float *x, int64_t n);

/* Rotate every row of a [rows, cols] row-major matrix (cols % 256 == 0). */
void wubumm_convrot_rotate_rows(float *w, int64_t rows, int64_t cols);

/* Build the explicit 256x256 normalized Hadamard matrix (row-major, H sym). */
void wubumm_convrot_matrix256(float *h);

/* Returns 0 when the butterfly transform matches the explicit matrix. */
int wubumm_convrot_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_CONVROT_H */
