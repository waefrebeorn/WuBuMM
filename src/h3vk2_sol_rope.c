/* h3vk2_sol_rope.c — see h3vk2_sol_rope.h. Float32 throughout, matching the reference's tensor math. */
#include "h3vk2_sol_rope.h"

#include <math.h>
#include <stdlib.h>

h3vk2_sol_rope *h3vk2_sol_rope_create(int t, int h, int w, int s, int st) {
    if (t <= 0 || h <= 0 || w <= 0) return NULL;
    const size_t n = (size_t)t * (size_t)h * (size_t)w;
    h3vk2_sol_rope *r = (h3vk2_sol_rope *)calloc(1, sizeof(*r));
    if (!r) return NULL;
    r->cos = (float *)calloc(n * H3_SOL_ROPE_HALF, sizeof(float));
    r->sin = (float *)calloc(n * H3_SOL_ROPE_HALF, sizeof(float));
    if (!r->cos || !r->sin) {
        h3vk2_sol_rope_destroy(r);
        return NULL;
    }
    r->t = t;
    r->h = h;
    r->w = w;
    r->s = s;
    r->st = st;

    /* arange(0, 1, 6 / ROPE_DIM) has ROPE_HALF entries, i.e. 6/ROPE_DIM = 8/64 = 0.125 per step */
    const float step = 6.0f / (float)H3_SOL_ROPE_DIM;
    float invf[H3_SOL_ROPE_HALF];
    for (int j = 0; j < H3_SOL_ROPE_HALF; j++)
        invf[j] = 1.0f / powf(H3_SOL_ROPE_THETA, (float)j * step);

    const float two_pi = 6.283185307179586f;

    size_t k = 0;
    for (int ti = 0; ti < t; ti++) {
        const int lt = (ti + st) % H3_SOL_BLOCK;
        const float tv = ((float)lt + 0.5f) / (float)H3_SOL_TIME_NORM * 2.0f - 1.0f;
        for (int yi = 0; yi < h; yi++) {
            const int ly = (yi + s) % H3_SOL_WINDOW;
            const float hy = ((float)ly + 0.5f) / (float)H3_SOL_WINDOW * 2.0f - 1.0f;
            for (int xi = 0; xi < w; xi++) {
                const int lx = (xi + s) % H3_SOL_WINDOW;
                const float wx = ((float)lx + 0.5f) / (float)H3_SOL_WINDOW * 2.0f - 1.0f;
                const float grid[3] = {tv, hy, wx};
                for (int axis = 0; axis < 3; axis++) {
                    for (int j = 0; j < H3_SOL_ROPE_HALF / 3; j++) {
                        const float ang = two_pi * grid[axis] * invf[j];
                        r->cos[k * H3_SOL_ROPE_HALF + axis * (H3_SOL_ROPE_HALF / 3) + j] = cosf(ang);
                        r->sin[k * H3_SOL_ROPE_HALF + axis * (H3_SOL_ROPE_HALF / 3) + j] = sinf(ang);
                    }
                }
                k++;
            }
        }
    }
    return r;
}

void h3vk2_sol_rope_destroy(h3vk2_sol_rope *r) {
    if (!r) return;
    free(r->cos);
    free(r->sin);
    free(r);
}

void h3vk2_sol_rope_apply(const h3vk2_sol_rope *r, int token, const int heads, const int head_dim,
                          float *x_heads) {
    if (!r || !x_heads || token < 0 || token >= r->t * r->h * r->w) return;
    const float *c = r->cos + (size_t)token * H3_SOL_ROPE_HALF;
    const float *s = r->sin + (size_t)token * H3_SOL_ROPE_HALF;
    for (int hd = 0; hd < heads; hd++) {
        float *x = x_heads + (size_t)hd * (size_t)head_dim;
        for (int j = 0; j < H3_SOL_ROPE_HALF; j++) {
            const float first = x[j];
            const float second = x[H3_SOL_ROPE_HALF + j];
            /* both products use the pre-rotation values, like _rotate_'s temporaries */
            const float first_sin = first * s[j];
            const float second_sin = second * s[j];
            x[j] = first * c[j] - second_sin;
            x[H3_SOL_ROPE_HALF + j] = second * c[j] + first_sin;
        }
    }
}
