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

void tae_latent_frame_to_nchw(const float *tokens, int T, int H, int W, int C, int t, float *nchw) {
    if (!tokens || !nchw || t < 0 || t >= T || H <= 0 || W <= 0 || C <= 0) return;
    for (int c = 0; c < C; c++)
        for (int h = 0; h < H; h++)
            for (int w = 0; w < W; w++) {
                const size_t tok = ((size_t)t * H + h) * W + w;
                nchw[((size_t)c * H + h) * W + w] = tokens[tok * C + c];
            }
}
