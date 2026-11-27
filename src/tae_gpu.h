#ifndef TAE_GPU_H
#define TAE_GPU_H

#include <stddef.h>
#include "tae_decode.h"
#include "wubumm_vk2.h"

/* Run the whole TAE chain on the GPU and write the decoded frame to `out`.
 *
 * `latent` is [tae_in_channels][h][w] float; `out` receives
 * [tae_out_channels][h * ratio][w * ratio]. The caller sizes `out`.
 *
 * The GPU path is expected to agree with tae_decode_frame() to float rounding, not bit-for-bit:
 * the shaders accumulate in float while the CPU conv accumulates in float too but in a
 * different instruction order (different FMA contraction), so a cosine comparison is the
 * meaningful gate. Bit-identity is only meaningful per kernel, which is how each was tested.
 *
 * Returns 0 on success; on failure returns -1 and, if errsz > 0, writes a message to err.
 */
int tae_gpu_decode(wubumm_vk_ctx_t *ctx, const tae_t *t,
                   const float *latent, int h, int w,
                   float *out, char *err, size_t errsz);

#endif /* TAE_GPU_H */
