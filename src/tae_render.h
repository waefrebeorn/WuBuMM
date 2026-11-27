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

#endif /* TAE_RENDER_H */
