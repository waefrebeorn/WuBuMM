/* frames_to_ppm.c - C11 viewer for the H3 VAE frame dump.
 *
 * Input : planar float32 [F][3][H][W], no header (what h3_vae_frames_c11.exe writes).
 * Output: one binary PPM (P6) per frame.
 *
 * The VAE's raw decoder output lives in ImageNet-normalised space, so mode 1 applies
 * _finalize_pixels: x*std + mean, clamp 0..1. Mode 0 assumes the frames are already 0..1.
 *
 * Usage: frames_to_ppm.exe <frames.f32> <F> <H> <W> <out_prefix> [mode]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <frames.f32> <F> <H> <W> <out_prefix> [mode]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    int F = atoi(argv[2]), H = atoi(argv[3]), W = atoi(argv[4]);
    const char *prefix = argv[5];
    int mode = argc > 6 ? atoi(argv[6]) : 1;

    const float mean[3] = { 0.485f, 0.456f, 0.406f };
    const float std[3]  = { 0.229f, 0.224f, 0.225f };

    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 1; }
    const size_t n = (size_t)F * 3 * H * W;
    float *buf = malloc(n * sizeof(float));
    if (!buf) return 1;
    if (fread(buf, sizeof(float), n, f) != n) {
        fprintf(stderr, "short read: expected %zu floats\n", n);
        return 1;
    }
    fclose(f);

    float mn = 1e30f, mx = -1e30f;
    for (size_t i = 0; i < n; i++) {
        if (buf[i] < mn) mn = buf[i];
        if (buf[i] > mx) mx = buf[i];
    }
    fprintf(stderr, "frames: %d x 3 x %d x %d   raw range [%.4f, %.4f]   mode=%d\n",
            F, H, W, mn, mx, mode);

    unsigned char *px = malloc((size_t)H * W * 3);
    if (!px) return 1;
    char name[1200];
    for (int fi = 0; fi < F; fi++) {
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                for (int c = 0; c < 3; c++) {
                    const size_t src = (((size_t)fi * 3 + c) * H + y) * W + x;
                    float v = buf[src];
                    if (mode == 1) v = v * std[c] + mean[c];
                    if (v < 0.0f) v = 0.0f;
                    if (v > 1.0f) v = 1.0f;
                    px[((size_t)y * W + x) * 3 + c] = (unsigned char)(v * 255.0f + 0.5f);
                }
        snprintf(name, sizeof(name), "%s_%03d.ppm", prefix, fi);
        FILE *o = fopen(name, "wb");
        if (!o) { fprintf(stderr, "cannot write %s\n", name); return 1; }
        fprintf(o, "P6\n%d %d\n255\n", W, H);
        fwrite(px, 1, (size_t)H * W * 3, o);
        fclose(o);
    }
    free(px);
    free(buf);
    printf("[frames_to_ppm] wrote %d frames to %s_%%03d.ppm\n", F, prefix);
    return 0;
}
