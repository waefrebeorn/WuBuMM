/* h3_latent_pin.c - see h3_latent_pin.h. C11, opaque struct, no globals, no I/O. */
#include "h3_latent_pin.h"

#include <stdlib.h>

struct h3_pin {
    size_t t, h, w;
    size_t r0, r1;      /* pinned row range in the canvas */
};

h3_pin_t *h3_pin_create(size_t t, size_t h, size_t w, size_t r0, size_t r1) {
    if (t == 0 || h == 0 || w == 0) return NULL;
    if (r1 > h) r1 = h;
    if (r0 > r1) return NULL;          /* an empty or inverted pin is a caller bug, not a silent no-op */
    h3_pin_t *p = (h3_pin_t *)calloc(1, sizeof *p);
    if (!p) return NULL;
    p->t = t; p->h = h; p->w = w; p->r0 = r0; p->r1 = r1;
    return p;
}

void h3_pin_destroy(h3_pin_t *p) { free(p); }

size_t h3_pin_apply(const h3_pin_t *p, float *lat, const float *pinned) {
    if (!p || !lat || !pinned) return 0;
    const size_t rows = p->r1 - p->r0;
    const size_t written = p->t * rows * p->w;
    if (written == 0) return 0;
    for (size_t ti = 0; ti < p->t; ++ti) {
        for (size_t r = p->r0; r < p->r1; ++r) {
            const size_t off = (ti * p->h + r) * p->w;
            /* exactly the pinned span, nothing either side of it */
            for (size_t c = 0; c < p->w; ++c) lat[off + c] = pinned[off + c];
        }
    }
    return written;
}

size_t h3_pin_apply_tokens(const h3_pin_t *p, float *lat, const float *pinned, size_t channels) {
    if (!p || !lat || !pinned || channels == 0) return 0;
    const size_t rows = p->r1 - p->r0;
    if (rows == 0) return 0;
    size_t tokens = 0;
    for (size_t f = 0; f < p->t; ++f) {
        /* token index of the pinned band start in this frame */
        const size_t base = (f * p->h + p->r0) * p->w;
        const size_t count = rows * p->w;
        float *dst = lat + base * channels;
        const float *src = pinned + base * channels;
        for (size_t i = 0; i < count * channels; ++i) dst[i] = src[i];
        tokens += count;
    }
    return tokens;
}

h3_pin_t *h3_pin_create_tokens(size_t frames, size_t rows, size_t cols, size_t pin_rows) {
    return h3_pin_create(frames, rows, cols, 0, pin_rows);
}

double h3_pin_generated_fraction(const h3_pin_t *p) {
    if (!p || p->h == 0) return 0.0;
    const double pinned = (double)(p->r1 - p->r0) / (double)p->h;
    return 1.0 - pinned;
}
