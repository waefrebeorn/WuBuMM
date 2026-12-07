/* h3_latent_resize.c -- spatial resize of a DiT patch latent state (LBH phase split).
 *
 * Usage: h3_latent_resize <in_patches.f32> <out_patches.f32> <new_latent_h> <new_latent_w>
 * In/out format: header int32 {T, Hp, Wp, 96} + f32 [T*Hp*Wp][96], where 96 = 24ch x 2x2
 * patch (channel-major within patch: c*4 + (py*2+px), matching the DiT unpatchify).
 * Resize happens in image space: unpack [T,24,2Hp,2Wp], bilinear to [T,24,2Hp2,2Wp2],
 * repack. T and channels unchanged. Audio state files pass through via `cp` in scripts. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

static void die(const char *m) { fprintf(stderr, "FATAL: %s\n", m); exit(1); }

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s <in.f32> <out.f32> <new_latent_h> <new_latent_w>\n", argv[0]); return 1; }
    const char *inpath = argv[1], *outpath = argv[2];
    int LH2 = atoi(argv[3]), LW2 = atoi(argv[4]);
    if (LH2 <= 0 || LW2 <= 0 || (LH2 % 2) || (LW2 % 2)) die("new latent dims must be positive even");
    FILE *fi = fopen(inpath, "rb");
    if (!fi) die("open in");
    int hd[4] = {0, 0, 0, 0};
    if (fread(hd, 4, 4, fi) != 4) die("header");
    int T = hd[0], Hp = hd[1], Wp = hd[2], CH = hd[3];
    if (CH != 96) die("expected 96ch patch latent");
    /* Args are new LATENT dims (tokens). Image space here = token space (2x2 patches of
     * tokens), so H1 = 2*Hp tokens in, H2 = LH2 tokens out; patches out = LH2/2. */
    int H1 = 2 * Hp, W1 = 2 * Wp, H2 = LH2, W2 = LW2;
    float *in = malloc((size_t)T * Hp * Wp * CH * 4);
    if (fread(in, 4, (size_t)T * Hp * Wp * CH, fi) != (size_t)T * Hp * Wp * CH) die("read patches");
    fclose(fi);
    /* unpack to [T,24,H1,W1] */
    float *img1 = malloc((size_t)T * 24 * H1 * W1 * 4);
    for (int t = 0; t < T; t++)
        for (int ph = 0; ph < Hp; ph++)
            for (int pw = 0; pw < Wp; pw++) {
                const float *pk = in + (((size_t)t * Hp + ph) * Wp + pw) * 96;
                for (int c = 0; c < 24; c++)
                    for (int py = 0; py < 2; py++)
                        for (int px = 0; px < 2; px++)
                            img1[(((size_t)t * 24 + c) * H1 + (2 * ph + py)) * W1 + (2 * pw + px)] = pk[c * 4 + py * 2 + px];
            }
    free(in);
    /* bilinear resize per (t,c) plane, align_corners=False (scale by ratio, half-pixel centers) */
    float *img2 = malloc((size_t)T * 24 * H2 * W2 * 4);
    double sy = (double)H1 / H2, sx = (double)W1 / W2;
    for (int t = 0; t < T; t++)
        for (int c = 0; c < 24; c++) {
            const float *src = img1 + ((size_t)t * 24 + c) * H1 * W1;
            float *dst = img2 + ((size_t)t * 24 + c) * H2 * W2;
            for (int y = 0; y < H2; y++) {
                double fy = (y + 0.5) * sy - 0.5;
                int y0 = (int)floor(fy); double wy = fy - y0;
                int ya = y0 < 0 ? 0 : (y0 > H1 - 1 ? H1 - 1 : y0);
                int yb = y0 + 1 < 0 ? 0 : (y0 + 1 > H1 - 1 ? H1 - 1 : y0 + 1);
                for (int x = 0; x < W2; x++) {
                    double fx = (x + 0.5) * sx - 0.5;
                    int x0 = (int)floor(fx); double wx = fx - x0;
                    int xa = x0 < 0 ? 0 : (x0 > W1 - 1 ? W1 - 1 : x0);
                    int xb = x0 + 1 < 0 ? 0 : (x0 + 1 > W1 - 1 ? W1 - 1 : x0 + 1);
                    double v = (1 - wy) * ((1 - wx) * src[ya * W1 + xa] + wx * src[ya * W1 + xb])
                             + wy * ((1 - wx) * src[yb * W1 + xa] + wx * src[yb * W1 + xb]);
                    dst[y * W2 + x] = (float)v;
                }
            }
        }
    free(img1);
    int Hp2 = LH2 / 2, Wp2 = LW2 / 2;
    float *out = malloc((size_t)T * Hp2 * Wp2 * 96 * 4);
    for (int t = 0; t < T; t++)
        for (int ph = 0; ph < Hp2; ph++)
            for (int pw = 0; pw < Wp2; pw++) {
                float *pk = out + (((size_t)t * Hp2 + ph) * Wp2 + pw) * 96;
                for (int c = 0; c < 24; c++)
                    for (int py = 0; py < 2; py++)
                        for (int px = 0; px < 2; px++)
                            pk[c * 4 + py * 2 + px] = img2[(((size_t)t * 24 + c) * H2 + (2 * ph + py)) * W2 + (2 * pw + px)];
            }
    free(img2);
    FILE *fo = fopen(outpath, "wb");
    if (!fo) die("open out");
    int oh[4] = {T, Hp2, Wp2, 96};
    fwrite(oh, 4, 4, fo);
    fwrite(out, 4, (size_t)T * Hp2 * Wp2 * 96, fo);
    fclose(fo);
    fprintf(stderr, "[resize] %dx%d -> %dx%d latent (%dx%d -> %dx%d px), T=%d\n", Hp, Wp, Hp2, Wp2, H1, W1, H2, W2, T);
    return 0;
}
