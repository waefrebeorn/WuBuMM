#ifndef TAE_RENDER_H
#define TAE_RENDER_H

#include <stddef.h>

/* Convert the decoder's PLANAR float output to interleaved 8-bit RGB for a PPM/screen.
 *
 * This exists as its own unit because getting it wrong is invisible: copying planar bytes
 * straight into an interleaved buffer produced an image that read as three repeated tiled
 * columns, sent a whole session hunting a decoder bug that did not exist, and passed every
 * numeric gate in between (see ledger L81 -> L82). Isolating it makes the mistake testable.
 *
 * rgb    : [3][plane] planar, channel c at rgb[c * plane + i]
 * out    : plane * 3 bytes, RGBRGB...
 * Values are clamped to [0,1] and NaN maps to 0, because the model does not clip upstream.
 */
void tae_rgb_planar_to_interleaved(const float *rgb, size_t plane, unsigned char *out);

/* Slice one frame out of the engine's TOKEN-MAJOR latent dump and lay it out as NCHW.
 *
 * The DiT writes data[((t*H + h)*W + w)*C + c]; the decoder wants [C][H][W]. A mistake here is
 * invisible to every other gate in the pipeline: the CPU decoder and the GPU decoder both read
 * the same NCHW buffer, so they agree with each other even when the transpose is wrong, and a
 * random latent produces plausible noise either way. Hence its own test.
 *
 * tokens : seq * C floats, seq = T*H*W
 * nchw   : C*H*W floats, out[c*H*W + h*W + w] = tokens[((t*H + h)*W + w)*C + c]
 */
void tae_latent_frame_to_nchw(const float *tokens, int T, int H, int W, int C, int t, float *nchw);

#endif /* TAE_RENDER_H */
