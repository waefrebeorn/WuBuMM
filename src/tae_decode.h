/* tae_decode.h — C11 TAE-H3 video decoder (latents -> RGB frames).
 *
 * Decodes MiniMax-H3 latents [24, H, W] to pixels [3, 16H, 16W] with the Tiny AutoEncoder
 * whose topology is recorded in docs/H3_TAE_DECODER.md. Conv net only: no attention, no
 * temporal mixing, so each latent frame decodes independently and the work tiles in space.
 *
 * Opaque struct by design: the caller never sees the module list or the weight tables.
 */
#ifndef TAE_DECODE_H
#define TAE_DECODE_H

#include <stddef.h>

typedef struct tae tae_t;

/* Open a TAE safetensors file and build the module sequence from its own shapes.
 * Returns NULL on any failure. */
tae_t *tae_open(const char *path);
int tae_channels_in(const tae_t *t);   /* 24 for the H3 TAE */
int tae_upsample_ratio(const tae_t *t);/* 16 for the H3 TAE */

/* Decode one frame. latents is [channels_in, h, w] planar float, out is
 * [3, h*ratio, w*ratio] planar float in 0..1 (not clamped - caller decides). */
int tae_decode_frame(tae_t *t, const float *latents, int h, int w, float *out);

/* Describe the built module chain to stderr, one line per module. Useful for verifying that
 * a checkpoint is really the architecture this decoder expects. */
void tae_dump(const tae_t *t);

void tae_close(tae_t *t);

#ifdef TAE_TEST_HOOKS
/* Compare the fast conv against an independent naive reference. Returns 0 on agreement. */
int tae_selftest_conv(void);
#endif

#endif /* TAE_DECODE_H */
