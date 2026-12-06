/* h3_inpaint_mask.c -- pixel-space mask -> per-row mask on MiniMax-H3's packed sequence grid.
 *
 * WHY THIS EXISTS
 * MiniMax-H3 denoises one packed sequence; its video rows are frame-major then row-major over
 * 2x2 latent patches. A mask that is going to select ROWS therefore has to be reduced on three
 * grids that no generic resize reproduces:
 *
 *   1. spatially by the video VAE's 16x compression, then again by the transformer's 2x2 patch.
 *      A row is one token -- it carries one timestep and is written back whole -- so the
 *      reduction over its four latent pixels is a MAXIMUM, not a mean. Max is the safe
 *      direction: a token the model must repaint can never be accidentally pinned to the source.
 *   2. temporally by the VAE's chunked causal grouping, which is NOT uniform: within a
 *      17-frame chunk (clip_length) the first kept latent frame covers one pixel frame and
 *      the next four cover four each -- the (1,4,4,4,4) cycle.
 *   3. onto a quantised grid, rounding UP so a partly-masked row never rounds to fully preserved.
 *      Every distinct mask value is an extra row in the transformer's modulation table.
 *
 * This is the C11 port of h3_inpaint_masks.py from diffusers-modular/minimax-h3-inpainting
 * (vendored at research/h3_inpaint/). Verified against a numpy implementation of the same spec:
 * byte-identical row masks on random masks (tools/test_inpaint_mask.py).
 *
 * INPUT   P5 .pgm (maxval <= 255) or raw f32 rows (--raw WxH). 1 = regenerate, 0 = preserve.
 * OUTPUT  f32 row mask, num_latent_frames * (lh/2) * (lw/2) values, frame-major then row-major
 *         over patches -- exactly the order patchify_video_latents produces.
 *
 * Usage:
 *   h3_inpaint_mask --mask m.pgm --lh 32 --lw 56 --out rowmask.bin [--frames N] [--levels 256]
 *   h3_inpaint_mask --mask m.f32 --raw 224x448 --frames 22 --lh 32 --lw 56 --out rowmask.bin
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define FRAMES_PER_CHUNK   17
#define PATCH_H            2
#define PATCH_W            2

static const int k_frames_per_latent[5] = {1, 4, 4, 4, 4};

static int read_pgm(const char *path, float **out, int *pw, int *ph)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    /* header: P5 <ws> width <ws> height <ws> maxval <single ws> */
    char magic[3] = {0};
    if (fscanf(f, "%2s", magic) != 1 || strcmp(magic, "P5") != 0) { fclose(f); return -2; }
    int w = 0, h = 0, mx = 0;
    /* skip comments */
    int c;
    for (;;) {
        c = fgetc(f);
        if (c == '#') { while ((c = fgetc(f)) != '\n' && c != EOF) {} }
        else if (c == EOF) { fclose(f); return -3; }
        else { ungetc(c, f); break; }
    }
    if (fscanf(f, "%d %d %d", &w, &h, &mx) != 3 || w <= 0 || h <= 0 || mx <= 0 || mx > 255) {
        fclose(f); return -4;
    }
    fgetc(f); /* the single whitespace byte after maxval */
    size_t n = (size_t)w * (size_t)h;
    unsigned char *buf = malloc(n);
    if (!buf) { fclose(f); return -5; }
    if (fread(buf, 1, n, f) != n) { free(buf); fclose(f); return -6; }
    float *m = malloc(n * sizeof(float));
    if (!m) { free(buf); fclose(f); return -7; }
    for (size_t i = 0; i < n; i++) m[i] = (float)buf[i] / (float)mx;
    free(buf);
    fclose(f);
    *out = m; *pw = w; *ph = h;
    return 0;
}

static int read_raw_f32(const char *path, int w, int h, int planes, float **out)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    size_t n = (size_t)w * (size_t)h * (size_t)planes;
    float *m = malloc(n * sizeof(float));
    if (!m) { fclose(f); return -2; }
    if (fread(m, sizeof(float), n, f) != n) { free(m); fclose(f); return -3; }
    fclose(f);
    *out = m;
    return 0;
}

/* PyTorch adaptive_max_pool2d band boundaries: start = floor(i*in/out), end = ceil((i+1)*in/out). */
static void band(int i, int in, int out, int *s, int *e)
{
    *s = (int)floor((double)i * (double)in / (double)out);
    *e = (int)ceil((double)(i + 1) * (double)in / (double)out);
    if (*e <= *s) *e = *s + 1;               /* never an empty band */
    if (*e > in) *e = in;
    if (*s >= in) *s = in - 1;
}

/* (start,end) pixel frame range for each latent frame -- the (1,4,4,4,4) cycle inside 17-frame chunks. */
static void latent_frame_groups(int num_frames, int num_latent, int *gs, int *ge)
{
    int starts[6], acc = 0;
    for (int i = 0; i < 5; i++) { starts[i] = acc; acc += k_frames_per_latent[i]; }
    starts[5] = acc;
    for (int i = 0; i < num_latent; i++) {
        int cyc = i % 5;
        int base = (i / 5) * FRAMES_PER_CHUNK;
        int s = base + starts[cyc];
        int e = s + k_frames_per_latent[cyc];
        if (s > num_frames - 1) s = num_frames - 1;
        if (e > num_frames) e = num_frames;
        if (e <= s) e = s + 1;
        gs[i] = s; ge[i] = e;
    }
    /* a frame count ending mid-chunk leaves a tail no latent frame's own span reaches; the VAE
     * encodes it into the last latent frame, so that is where its coverage belongs. */
    ge[num_latent - 1] = num_frames;
}

static void usage(void)
{
    fprintf(stderr,
        "usage: h3_inpaint_mask --mask M --lh LH --lw LW --out OUT\n"
        "                        [--frames N] [--levels 256] [--raw WxH]\n"
        "  M        P5 .pgm (maxval<=255) or, with --raw, flat f32 rows\n"
        "  --lh/--lw  LATENT height/width (before the 2x2 patch), e.g. 32 56\n"
        "  --frames   pixel frames in the clip (default: mask height; required for --raw)\n"
        "  --levels   quantisation steps (default 256)\n");
}

int main(int argc, char **argv)
{
    const char *mask_path = NULL, *out_path = NULL;
    int lh = 0, lw = 0, frames = 0, levels = 256, raw_w = 0, raw_h = 0, latent_frames = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mask") && i + 1 < argc) mask_path = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--lh") && i + 1 < argc) lh = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lw") && i + 1 < argc) lw = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--frames") && i + 1 < argc) frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--latent-frames") && i + 1 < argc) latent_frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--levels") && i + 1 < argc) levels = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--raw") && i + 1 < argc) sscanf(argv[++i], "%dx%d", &raw_w, &raw_h);
        else { usage(); return 2; }
    }
    if (!mask_path || !out_path || lh <= 0 || lw <= 0 || (lh % PATCH_H) || (lw % PATCH_W)) {
        usage(); return 2;
    }

    float *mask = NULL;
    int pw = 0, ph = 0;
    int rc;
    if (raw_w > 0 && raw_h > 0) {
        if (frames <= 0) frames = 1;
        rc = read_raw_f32(mask_path, raw_w, raw_h, frames, &mask);
        pw = raw_w; ph = raw_h;
    } else {
        rc = read_pgm(mask_path, &mask, &pw, &ph);
    }
    if (rc) { fprintf(stderr, "h3_inpaint_mask: cannot read %s (rc=%d)\n", mask_path, rc); return 3; }
    if (frames <= 0) frames = 1;               /* a .pgm holds exactly one frame */
    if (raw_w <= 0 && frames != 1) {
        fprintf(stderr, "h3_inpaint_mask: a .pgm holds one frame; use --raw WxH for a multi-frame mask\n");
        return 3;
    }

    /* Latent frames for a clip of `frames` pixel frames. The VAE keeps 5 latents per 17-frame chunk
     * plus 2, so a 17n+5 clip yields 5n+2 -- the geometry the checkpoint was trained on. Pass
     * --latent-frames to override with whatever the layout step resolved. */
    int num_latent = latent_frames;
    if (num_latent <= 0) num_latent = (frames >= 5) ? (5 * ((frames - 5) / FRAMES_PER_CHUNK) + 2) : 2;
    if (num_latent < 1) num_latent = 1;

    /* 1. spatial: adaptive max pool onto the latent grid, for every pixel frame */
    float *red = malloc((size_t)num_latent * (size_t)lh * (size_t)lw * sizeof(float));
    float *tmp = malloc((size_t)lh * (size_t)lw * sizeof(float));
    if (!red || !tmp) { fprintf(stderr, "oom\n"); return 4; }

    /* 2. temporal grouping first (cheaper: pool only the frames each latent frame uses) */
    int *gs = malloc(sizeof(int) * (size_t)num_latent), *ge = malloc(sizeof(int) * (size_t)num_latent);
    if (!gs || !ge) { fprintf(stderr, "oom\n"); return 4; }
    latent_frame_groups(frames, num_latent, gs, ge);

    for (int t = 0; t < num_latent; t++) {
        for (int y = 0; y < lh; y++) {
            int ys, ye; band(y, ph, lh, &ys, &ye);
            for (int x = 0; x < lw; x++) {
                int xs, xe; band(x, pw, lw, &xs, &xe);
                float mx = 0.0f;
                for (int f = gs[t]; f < ge[t]; f++) {
                    const float *row = mask + (size_t)f * (size_t)pw * (size_t)ph;
                    for (int yy = ys; yy < ye; yy++)
                        for (int xx = xs; xx < xe; xx++) {
                            float v = row[(size_t)yy * (size_t)pw + (size_t)xx];
                            if (v > mx) mx = v;
                        }
                }
                tmp[(size_t)y * (size_t)lw + (size_t)x] = mx;
            }
        }
        /* 3. patch: a row is one token, so take the strongest of its 2x2 latent pixels */
        for (int py = 0; py < lh / PATCH_H; py++)
            for (int px = 0; px < lw / PATCH_W; px++) {
                float mx = 0.0f;
                for (int dy = 0; dy < PATCH_H; dy++)
                    for (int dx = 0; dx < PATCH_W; dx++) {
                        float v = tmp[(size_t)(py * PATCH_H + dy) * (size_t)lw + (size_t)(px * PATCH_W + dx)];
                        if (v > mx) mx = v;
                    }
                /* quantise, rounding UP: a partly masked row never rounds to fully preserved */
                if (levels > 0) {
                    float q = ceilf(mx * (float)levels) / (float)levels;
                    if (q > 1.0f) q = 1.0f;
                    mx = q;
                }
                red[(size_t)t * (size_t)(lh / PATCH_H) * (size_t)(lw / PATCH_W)
                    + (size_t)py * (size_t)(lw / PATCH_W) + (size_t)px] = mx;
            }
    }

    size_t nrows = (size_t)num_latent * (size_t)(lh / PATCH_H) * (size_t)(lw / PATCH_W);
    FILE *fo = fopen(out_path, "wb");
    if (!fo) { fprintf(stderr, "h3_inpaint_mask: cannot write %s\n", out_path); return 5; }
    fwrite(red, sizeof(float), nrows, fo);
    fclose(fo);

    float mn = 1.0f, mxs = 0.0f; double sum = 0.0;
    for (size_t i = 0; i < nrows; i++) {
        if (red[i] < mn) mn = red[i];
        if (red[i] > mxs) mxs = red[i];
        sum += red[i];
    }
    fprintf(stderr,
            "h3_inpaint_mask: %dx%dx%d pixels -> %d latent frames (%d x %d rows) -> %zu values "
            "[min %.4f max %.4f mean %.4f] -> %s\n",
            pw, ph, frames, num_latent, lh / PATCH_H, lw / PATCH_W, nrows, mn, mxs, sum / (double)nrows,
            out_path);

    free(mask); free(red); free(tmp); free(gs); free(ge);
    return 0;
}
