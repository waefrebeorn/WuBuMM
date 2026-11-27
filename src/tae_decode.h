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

/* ---- introspection for alternative backends -------------------------------------------
 * The conventional path is tae_decode_frame() on the CPU. A GPU backend needs to walk the
 * same chain without breaking the opaque type, so these accessors hand out the module list
 * and the already-packed weights. Layouts are stated because they matter:
 *   conv w[j]  : packed [tap][co], tap = (i*k + ky)*k + kx   (the GPU kernel's native order)
 *   conv b[j]  : [co] or NULL
 *   skip       : [co][ci] (the CPU conv1x1 layout) or NULL when the skip is the identity
 * Getting these wrong is silent, so a backend should assert on element counts.
 */
#define TAE_STEP_CLAMP    0
#define TAE_STEP_RELU     1
#define TAE_STEP_UPSAMPLE 2
#define TAE_STEP_CONV     3
#define TAE_STEP_BLOCK    4

typedef struct {
    int kind;            /* TAE_STEP_* */
    int ci, co, k;
    /* Per-conv shapes for TAE_STEP_BLOCK. A block is conv(ci->co) followed by TWO conv(co->co),
     * so cci[1] is co, not ci. For most blocks the two are equal and the distinction is
     * invisible; module 13 (96->64) is the case where using ci for all three silently
     * corrupts everything downstream. */
    int cci[3], cco[3];
    const float *w[3];   /* TAE_STEP_CONV: w[0] only */
    const float *b[3];
    const float *skip;   /* TAE_STEP_BLOCK: [co][ci] 1x1, or NULL for identity */
} tae_step_t;

int    tae_num_steps(const tae_t *t);
int    tae_get_step(const tae_t *t, int idx, tae_step_t *out);
int    tae_in_channels(const tae_t *t);
int    tae_out_channels(const tae_t *t);
size_t tae_scratch_elems(const tae_t *t, int h, int w);   /* largest plane any step needs */
