/* h3_geom.h — model geometry derived from the checkpoint, not from #define.
 *
 * WHY: the FL2VA base exposed the pattern. Geometry and dtype were assumed in ~313 places
 * ("base checkpoint stores AdaLN as F16", MAX_SEQ 256, H=5376 across a dozen files), and the
 * assumption was correct for exactly one checkpoint. A constant that is right for today's file is a
 * latent bug: it does not fail, it silently reinterprets bytes.
 *
 * RULE: read the shapes the file declares, compare against what this binary was compiled for, and
 * fail with the exact field, the file's value and the compiled value. Never guess, never coerce.
 */
#ifndef H3_GEOM_H
#define H3_GEOM_H

#include <stdint.h>

#include "wubumm_safetensors.h"

typedef struct {
    int n_blocks;
    int hidden;      /* residual width                       */
    int ih;          /* qkv inner width (heads * head_dim)   */
    int heads;
    int head_dim;
    int fd;          /* ffn inner (fc1 outputs 2*fd)         */
    int text_dim;    /* text encoder width                   */
    int te;          /* timestep-embed / adaLN input width   */
    int adaln_sz;    /* adaLN output width                   */
    int latent_c;    /* video latent channels                */
} h3_geom_t;

/* Derive geometry from the tensor shapes in an open safetensors file.
 * Returns 0 on success; <0 if a required tensor is missing or a shape is inconsistent. */
int h3_geom_from_st(wubumm_st_t *st, h3_geom_t *out);

/* What this binary was compiled for (the #define values, in one place). */
void h3_geom_expected(h3_geom_t *out);

/* Compare the file's declared tensor extent against its actual size.
 * Returns 0 when whole, 1 when truncated (and prints the shortfall), -1 if unusable. */
int h3_geom_check_size(wubumm_st_t *st);

/* Compare and log. Returns 0 when equal, 1 when they differ (details printed),
 * -1 when either side is unavailable. Differences are NOT silently accepted. */
int h3_geom_verify(wubumm_st_t *st, const char *label);

/* Human-readable one-line summary. */
void h3_geom_print(const char *label, const h3_geom_t *g);

#endif /* H3_GEOM_H */
