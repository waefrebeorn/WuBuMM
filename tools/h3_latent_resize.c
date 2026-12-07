/* h3_latent_resize.c -- spatial resize of a DiT patch latent state (LBH phase split).
 *
 * Usage: h3_latent_resize <in_patches.f32> <out_patches.f32> <new_latent_h> <new_latent_w> [sigma seed]
 * In/out format: header int32 {T, Hp, Wp, 96} + f32 [T*Hp*Wp][96], where 96 = 24ch x 2x2
 * patch (channel-major within patch: c*4 + (py*2+px), matching the DiT unpatchify).
 * Resize happens in image space: unpack [T,24,2Hp,2Wp], bilinear to [T,24,2Hp2,2Wp2],
 * repack. T and channels unchanged. Audio state files pass through via `cp` in scripts.
 *
 * LBH v2 (correct form): resize the CLEAN x0 latent (full low-res sampling), then
 * re-noise to the resume sigma: x = (1-sigma)*x + sigma*eps (flow-matching state at
 * sigma). Resizing a mid-sampling sigma-state instead destroys its noise spectrum
 * (measured: rms 0.92->0.66, neighbour corr 0.05->0.69) and step 2 melts.
 * Pass sigma (e.g. 0.8653) + seed to enable; omit for plain resize (identity gates). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

static void die(const char *m) { fprintf(stderr, "FATAL: %s\n", m); exit(1); }

/* x = (1-sigma)*x + sigma*eps, eps iid N(0,1), seeded Box-Muller/LCG. Shared by the
 * video repack renoise and the --audio mode below. */
static void renoise_inplace(float *v, size_t n, double sigma, uint64_t *st) {
    double a = 1.0 - sigma, b = sigma;
    double spare = 0.0; int have_spare = 0;
    for (size_t i = 0; i < n; i++) {
        double g;
        if (have_spare) { g = spare; have_spare = 0; }
        else {
            double u1, u2;
            do { *st = *st * 6364136223846793005ULL + 1442695040888963407ULL; u1 = (double)(*st >> 11) * (1.0 / 9007199254740992.0); } while (u1 <= 0.0);
            *st = *st * 6364136223846793005ULL + 1442695040888963407ULL; u2 = (double)(*st >> 11) * (1.0 / 9007199254740992.0);
            double r = sqrt(-2.0 * log(u1)), th = 6.283185307179586 * u2;
            g = r * cos(th); spare = r * sin(th); have_spare = 1;
        }
        v[i] = (float)(a * v[i] + b * g);
    }
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s <in.f32> <out.f32> <new_latent_h> <new_latent_w> [sigma seed]\n       %s --audio <in_audio.f32> <out_audio.f32> <sigma> <seed>\n", argv[0], argv[0]); return 1; }
    if (argc >= 6 && strcmp(argv[1], "--audio") == 0) {
        /* LBH v2: audio state from a full low-res run is CLEAN (sigma=0); the resume step
         * expects the sigma-level mid-state. Re-noise identically to the video latent. */
        double sigma = atof(argv[4]);
        uint64_t st = strtoull(argv[5], NULL, 10);
        FILE *fi = fopen(argv[2], "rb"); if (!fi) die("audio open in");
        int ah[2] = {0, 0};
        if (fread(ah, 4, 2, fi) != 2) die("audio header");
        if (ah[1] != 32 || ah[0] <= 0) die("audio shape");
        float *buf = malloc((size_t)ah[0] * 32 * 4);
        if (fread(buf, 4, (size_t)ah[0] * 32, fi) != (size_t)ah[0] * 32) die("audio read");
        fclose(fi);
        renoise_inplace(buf, (size_t)ah[0] * 32, sigma, &st);
        FILE *fo = fopen(argv[3], "wb"); if (!fo) die("audio open out");
        fwrite(ah, 4, 2, fo);
        fwrite(buf, 4, (size_t)ah[0] * 32, fo);
        fclose(fo);
        fprintf(stderr, "[resize] audio renoised to sigma=%.4f rows=%d\n", sigma, ah[0]);
        return 0;
    }
    const char *inpath = argv[1], *outpath = argv[2];
    int LH2 = atoi(argv[3]), LW2 = atoi(argv[4]);
    double renoise_sigma = (argc > 5) ? atof(argv[5]) : 0.0;
    uint64_t rng_state = (argc > 6) ? (uint64_t)strtoull(argv[6], NULL, 10) : 12345ULL;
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
    if (renoise_sigma > 0.0) {
        /* x = (1-sigma)*x + sigma*eps. Restores the sigma-level noise spectrum bilinear resize removes. */
        size_t n = (size_t)T * 24 * H2 * W2;
        renoise_inplace(img2, n, renoise_sigma, &rng_state);
        fprintf(stderr, "[resize] renoised to sigma=%.4f\n", renoise_sigma);
    }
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
