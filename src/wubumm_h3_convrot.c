/* wubumm_h3_convrot.c — radix-4 Hadamard butterflies, the C11 twin of comfy_kitchen's ConvRot.
 *
 * H_256 = H4 (x) H4 (x) H4 (x) H4 / 16, and applying a Kronecker product to a vector decomposes into
 * one radix-4 butterfly per level:
 *
 *   (A (x) B) x  ==  apply B to each of the 4 contiguous sub-blocks, then apply A across the four
 *                    sub-blocks element-wise.
 *
 * So the transform is: recurse into 4 contiguous quarters, then 4-point butterflies across the
 * quarters, four levels deep, then scale by 1/16 (= 1/sqrt(256)). Recursion is written iteratively
 * to keep the hot path branch-light; the order of the four sums is fixed so results are reproducible.
 */
#include "wubumm_h3_convrot.h"

#define H3CR_GROUP 256
#define H3CR_SCALE (1.0f / 16.0f)

/* One regular-H4 butterfly: y = H4 * a, in the fixed order y0..y3. */
static void h4_butterfly(float *a)
{
    const float x0 = a[0], x1 = a[1], x2 = a[2], x3 = a[3];
    a[0] = (x0 + x1) + (x2 - x3);
    a[1] = (x0 + x1) - (x2 - x3);
    a[2] = (x0 - x1) + (x2 + x3);
    a[3] = -(x0 - x1) + (x2 + x3);
}

/* Transform in place: 4 levels of radix-4, stride 1, 4, 16, 64 within each 256-group.
 *
 * Level stride s combines positions (base + j*s) for j = 0..3, with base sweeping the group. This is
 * the same ordering the recursive (A (x) B) decomposition produces, walked breadth-first.
 */
static void group_transform(float *g)
{
    for (size_t s = 1; s < H3CR_GROUP; s *= 4) {
        for (size_t base = 0; base < H3CR_GROUP; base += 4 * s) {
            for (size_t i = 0; i < s; i++) {
                float *p = g + base + i;
                float v[4] = {p[0], p[s], p[2 * s], p[3 * s]};
                h4_butterfly(v);
                p[0] = v[0];
                p[s] = v[1];
                p[2 * s] = v[2];
                p[3 * s] = v[3];
            }
        }
    }
    for (size_t i = 0; i < H3CR_GROUP; i++) g[i] *= H3CR_SCALE;
}

int wubumm_h3_convrot_rotate(float *x, size_t n)
{
    if (!x || n == 0 || (n % H3CR_GROUP) != 0) return -1;
    for (size_t off = 0; off < n; off += H3CR_GROUP) group_transform(x + off);
    return 0;
}

int wubumm_h3_convrot_rotate_into(const float *x, float *y, size_t n)
{
    if (!x || !y || n == 0 || (n % H3CR_GROUP) != 0) return -1;
    for (size_t off = 0; off < n; off += H3CR_GROUP) {
        float g[H3CR_GROUP];
        for (size_t i = 0; i < H3CR_GROUP; i++) g[i] = x[off + i];
        group_transform(g);
        for (size_t i = 0; i < H3CR_GROUP; i++) y[off + i] = g[i];
    }
    return 0;
}

void wubumm_h3_convrot_matrix(float *out)
{
    if (!out) return;
    /* Row r of H = kron^4(H4)/16: iterating the four base-4 digits of r, the entry is the product of
     * the corresponding H4 entries. Build by applying the transform to the identity basis instead —
     * 256 transforms of 256 elements, trivially cheap and immune to index mistakes. */
    for (size_t r = 0; r < H3CR_GROUP; r++) {
        float e[H3CR_GROUP];
        for (size_t i = 0; i < H3CR_GROUP; i++) e[i] = 0.0f;
        e[r] = 1.0f;
        group_transform(e);
        /* group_transform maps a basis vector to a *column* of H; H is symmetric, so it is the row. */
        for (size_t c = 0; c < H3CR_GROUP; c++) out[r * H3CR_GROUP + c] = e[c];
    }
}
