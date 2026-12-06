/* test_dwd_apply.c — plumbing gate for the DWD decode bridge.
 *
 * Not a quality test: it feeds deterministic pseudo-random hidden rows and a zero t_emb through the
 * whole path (adapter load -> dwd_norm_out -> Sol head -> pixels) and asserts the plumbing is sound:
 * the pixel buffer is the right size, the frame count matches h3vk2_sol_head_frames, every value is
 * finite, and the output actually responds to its input (two different inputs give different pixels).
 */
#include "h3vk2_dwd_apply.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int fails;
#define CHECK(c, fmt, ...) do { \
    if (c) printf("ok  : " fmt "\n", ##__VA_ARGS__); \
    else { printf("FAIL: " fmt "\n", ##__VA_ARGS__); fails++; } } while (0)

#define ADAPTER "C:/HOT/models/pi3/models/loras/pi_h3_2step_dwd_adapter_int8_convrot.safetensors"

static unsigned rs = 12345u;
static float rnd(void) { rs = rs * 1103515245u + 12345u; return ((float)((rs >> 16) & 0x7fff) / 16384.0f) - 1.0f; }

int main(void)
{
    char err[512] = {0};
    h3vk2_dwd_decoder *d = h3vk2_dwd_decoder_open(ADAPTER, 5376, 8, 1e-5f, err, sizeof err);
    if (!d) { printf("FAIL: open: %s\n", err); return 1; }
    printf("ok  : decoder open, weights %.3f GB\n", (double)h3vk2_dwd_decoder_bytes(d) / 1e9);

    const int t = 2, h = 2, w = 2;              /* 8 tokens -> 5 frames of 64x64 */
    const size_t ntok = (size_t)t * h * w;
    const size_t nfeat = ntok * 5376;

    float *feat = malloc(nfeat * sizeof(float));
    float *feat2 = malloc(nfeat * sizeof(float));
    if (!feat || !feat2) { printf("FAIL: oom features\n"); return 1; }
    for (size_t i = 0; i < nfeat; i++) feat[i] = rnd();
    /* NOT a scaled copy: dwd_norm_out is a LayerNorm, which is scale-invariant per row, so 1.5*feat
     * would decode to bit-identical pixels and the "responds to input" check would be meaningless. */
    for (size_t i = 0; i < nfeat; i++) feat2[i] = rnd();

    int frames = 0;
    const size_t npix = h3vk2_dwd_pixels_needed(d, t, h, w, &frames);
    CHECK(frames == 5, "frames for t=2 is 5 (1 + (2-1)*SOL_PATCH_T)");
    CHECK(npix == (size_t)frames * 3 * 64 * 64, "pixel count = frames*3*64*64 (%zu)", npix);

    float *pix = malloc(npix * sizeof(float));
    float *pix2 = malloc(npix * sizeof(float));
    if (!pix || !pix2) { printf("FAIL: oom pixels\n"); return 1; }

    float t_emb[8] = {0};
    CHECK(h3vk2_dwd_decode(d, feat, t_emb, t, h, w, pix, &frames) == 0, "decode runs end to end");
    CHECK(frames == 5, "decode reports 5 frames");

    double mn = 1e30, mx = -1e30; int finite = 1;
    for (size_t i = 0; i < npix; i++) {
        if (!isfinite(pix[i])) { finite = 0; break; }
        if (pix[i] < mn) mn = pix[i];
        if (pix[i] > mx) mx = pix[i];
    }
    CHECK(finite, "all %zu pixel values finite", npix);
    printf("     pixel range [%.4f, %.4f]\n", mn, mx);

    CHECK(h3vk2_dwd_decode(d, feat2, t_emb, t, h, w, pix2, &frames) == 0, "second decode runs");
    double diff = 0.0, mag = 0.0;
    for (size_t i = 0; i < npix; i++) { diff += fabs((double)pix[i] - (double)pix2[i]); mag += fabs((double)pix[i]); }
    CHECK(diff > 1e-3 * (mag + 1e-9), "output responds to input (mean |d| = %.5f)", diff / (double)npix);

    /* determinism */
    float *pix3 = malloc(npix * sizeof(float));
    h3vk2_dwd_decode(d, feat, t_emb, t, h, w, pix3, &frames);
    int same = 1;
    for (size_t i = 0; i < npix; i++) if (pix3[i] != pix[i]) { same = 0; break; }
    CHECK(same, "same input reproduces the same pixels exactly");

    free(pix3); free(pix2); free(pix); free(feat2); free(feat);
    h3vk2_dwd_decoder_close(d);
    printf("\n%s (%d failure%s)\n", fails ? "GATE FAILED" : "GATE PASSED", fails, fails == 1 ? "" : "s");
    return fails ? 1 : 0;
}
