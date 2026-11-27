/* tae_render.c — planar -> interleaved RGB. See tae_render.h for why this is its own file. */
#include "tae_render.h"

void tae_rgb_planar_to_interleaved(const float *rgb, size_t plane, unsigned char *out) {
    if (!rgb || !out || plane == 0) return;
    for (size_t i = 0; i < plane; i++) {
        for (int c = 0; c < 3; c++) {
            double v = (double)rgb[(size_t)c * plane + i];
            if (!(v > 0.0)) v = 0.0;   /* NaN fails this test and becomes 0, as intended */
            if (v > 1.0) v = 1.0;
            out[i * 3 + (size_t)c] = (unsigned char)(v * 255.0 + 0.5);
        }
    }
}
