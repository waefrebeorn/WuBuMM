/* wubumm_h3_rope.c — see wubumm_h3_rope.h for the reference and the two defects it fixes. */
#include "wubumm_h3_rope.h"

#include <math.h>
#include <stddef.h>

int wubumm_h3_rope_freqs(const double *positions, int seq, const float *inv_freq, int n_freq,
                         float *cos_out, float *sin_out)
{
    if (!positions || !inv_freq || !cos_out || !sin_out) return -1;
    if (seq <= 0 || n_freq <= 0) return -1;

    const int width = 3 * n_freq;
    for (int s = 0; s < seq; s++) {
        const double *p = positions + (size_t)s * 3;
        for (int axis = 0; axis < 3; axis++) {
            /* reference order: fp32 position, fp32 multiply, fp32 cos/sin */
            const float pos = (float)p[axis];
            for (int i = 0; i < n_freq; i++) {
                const size_t d = (size_t)s * width + (size_t)axis * n_freq + i;
                /* fp32 position x fp32 inv_freq, exactly as the reference multiplies; cosf is
                 * correctly rounded on glibc (measured identical to double-cos + round). */
                const float angle = pos * inv_freq[i];
                cos_out[d] = cosf(angle);
                sin_out[d] = sinf(angle);
            }
        }
    }
    return 0;
}

int wubumm_h3_rope_duplicate(const float *in, int seq, int width, float *out)
{
    if (!in || !out || seq <= 0 || width <= 0) return -1;
    const size_t full = (size_t)width * 2;
    for (int s = 0; s < seq; s++) {
        const float *src = in + (size_t)s * width;
        float *dst = out + (size_t)s * full;
        for (int d = 0; d < width; d++) {
            dst[d] = src[d];
            dst[width + d] = src[d];
        }
    }
    return 0;
}
