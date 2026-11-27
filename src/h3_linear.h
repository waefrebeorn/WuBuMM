#ifndef H3_LINEAR_H
#define H3_LINEAR_H

#include <stdint.h>

/* Matmul kernels for the CPU token refiner:  out[M,N] = x[M,K] @ W[N,K]^T
 *
 * Layouts are row-major throughout and W is stored as [N][K] (torch nn.Linear layout, so this is
 * a plain dot product per output element, not a transposed multiply).
 *
 * Three variants exist because they answer three different questions:
 *
 *   h3_linear_naive      the original engine loop, one dot product at a time. Re-streams the
 *                        whole weight matrix once per token, which for the refiner's ffn-up shape
 *                        (N=14336, K=5376, M=76) is 23 GB per call - DRAM-bound, not FLOP-bound.
 *   h3_linear_blocked8   MB=8 tokens share each weight load, 8-wide FMA. 5.2-9.5x faster than
 *                        naive. REORDERS the summation (8 lanes + horizontal add), so its output
 *                        differs from naive at ~1e-6 relative and needs the cosine gate.
 *   h3_linear_bf16       same blocking and the SAME FMA order as blocked8, but reads bf16 weights
 *                        straight from the checkpoint mapping and widens 8 lanes in the inner
 *                        loop. Bit-identical to blocked8 (widening is an exact shift) while
 *                        halving weight traffic and removing the f32 staging copy entirely.
 */
void h3_linear_naive(float *out, const float *x, const float *w, int M, int N, int K);
void h3_linear_blocked8(float *out, const float *x, const float *w, int M, int N, int K);
void h3_linear_bf16(float *out, const float *x, const uint16_t *w, int M, int N, int K);

#endif /* H3_LINEAR_H */
