/* h3_latent_pin.h - spatial latent pinning: keep a region of the latent canvas byte-exact while the
 * sampler draws the rest. C11, opaque, no dependencies.
 *
 * Technique (from h3-side-by-side-chain, verified against its README): the source video is placed in one
 * strip of a larger canvas and that strip is pinned; the sampler generates the other strip. The mask is 0 on
 * the pinned region and 1 on the generated region. This is a sampling-time operation only - no LoRA, no
 * model change, no fine-tune.
 *
 * The one rule that makes it work: the pinned region must be restored at EVERY step, not just at the start,
 * otherwise the sampler drifts it. `h3_pin_apply` is meant to be called after each solver step.
 */
#ifndef H3_LATENT_PIN_H
#define H3_LATENT_PIN_H

#include <stddef.h>
#include <stdint.h>

typedef struct h3_pin h3_pin_t;

/* Build a mask over a latent canvas of `t` frames x `h` rows x `w` cols.
 * mask[i] = 0 -> pinned (never modified), 1 -> generated.
 * The pinned box is rows [r0, r1) - the classic side-by-side layout pins one horizontal strip. */
h3_pin_t *h3_pin_create(size_t t, size_t h, size_t w, size_t r0, size_t r1);
void      h3_pin_destroy(h3_pin_t *p);

/* Restore the pinned region of `lat` from `pinned` (both t*h*w floats, row-major [t][h][w]).
 * Returns the number of floats written back (0 means nothing was pinned, which is a bug at the caller). */
size_t h3_pin_apply(const h3_pin_t *p, float *lat, const float *pinned);

/* Fraction of the canvas that is generated, in [0,1]. For logging: a run where this is 0 or 1 is not a swap. */
double h3_pin_generated_fraction(const h3_pin_t *p);

/* Token-level variant for the engine, whose latent is [frames*rows*cols][channels] (token-major), not
 * [t][h][w]. The pinned region is the top `pin_rows` of every frame, which is the band the swap keeps. */
h3_pin_t *h3_pin_create_tokens(size_t frames, size_t rows, size_t cols, size_t pin_rows);
size_t h3_pin_apply_tokens(const h3_pin_t *p, float *lat, const float *pinned, size_t channels);

#endif /* H3_LATENT_PIN_H */
