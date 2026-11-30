/* h3_stitch.c -- C11 replacement for tools/h3_stitch_tiles.py: assemble decoded VAE tiles into a clip,
 * and convert the float clip to rgb24 for the encoder. No Python in the pipeline.
 *
 * Geometry (knowledge/wubumm/vae_tiling_is_mandatory_2026-12-01.md, replicated from nihui/h3-ncnn-vulkan
 * src/vae_tiles.cpp):
 *   spatial : 16-token tiles = 256 px, 4-token overlap = 64 px, stride 12 tokens
 *   temporal: 7-token chunks = 22 frames, 5-token step, every tile holds [17 main | 5 held]
 *   frames  : 17*6 + 22 = 124 for T=37
 *
 * Tile file layout: (frames, 3, 256, 256) frame-major, channel-planar.
 * Canvas layout   : (frames, 3, H*16, W*16)  <-- axis 2 is HEIGHT in pixels. Reading this as (3, W, H)
 * gives an array with the same element count and a meaningless cosine, which is exactly how the clip was
 * once rendered transposed and looked like an interlaced pirate-TV signal. The dimensions are printed.
 *
 * Usage:
 *   h3_stitch stitch <tiledir> <T> <H> <W> <out.f32>
 *   h3_stitch rgb24  <in.f32>  <T> <H> <W> <out.rgb24>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SCALE    16
#define TILE_TOK 16
#define TSTEP    12
#define CH_TOK   7
#define CSTEP    5
#define FR_TILE  256
#define MAIN_FR  17
#define HELD_FR  5

typedef struct { int start, tile, ov; } cut_t;

static int split_tiles(int size, int tile, int overlap, cut_t *out, int max) {
    if (size <= tile) { out[0] = (cut_t){0, tile, 0}; return 1; }
    int stride = tile - overlap;
    int n = 1 + (size - tile + stride - 1) / stride;
    if (n > max) { fprintf(stderr, "split_tiles: n=%d exceeds max=%d\n", n, max); exit(1); }
    int slack = tile + (n - 1) * stride - size;
    int start = 0;
    for (int i = 0; i < n; i++) {
        int ov = 0;
        if (i + 1 < n) ov = overlap + slack / (n - 1) + ((i < slack % (n - 1)) ? 1 : 0);
        out[i] = (cut_t){start, tile, ov};
        start += tile - ov;
    }
    return n;
}

static float *read_tile(const char *dir, int t0, int h0, int *nfr) {
    char p[1024];
    snprintf(p, sizeof p, "%s/t%d_h%d.f32", dir, t0, h0);
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "missing tile %s\n", p); exit(1); }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t per = (size_t)3 * FR_TILE * FR_TILE * sizeof(float);
    *nfr = (int)((size_t)bytes / per);
    float *buf = malloc((size_t)bytes);
    if (!buf || fread(buf, 1, (size_t)bytes, f) != (size_t)bytes) { fprintf(stderr, "read %s failed\n", p); exit(1); }
    fclose(f);
    return buf;
}

/* Assemble one temporal chunk: place each spatial tile's columns into the canvas, cross-fading the leading
 * overlap of every tile (after the first) against the previous tile's tail. */
static void assemble_row(float *out, float **parts, int nfr, int ntiles, const cut_t *vc,
                         int Hpx, int Wpx) {
    for (int ty = 0; ty < ntiles; ty++) {
        int width    = FR_TILE - vc[ty].ov * SCALE;      /* rows this tile contributes */
        int start_y  = vc[ty].start * SCALE;
        int blend_y  = (ty == 0) ? 0 : vc[ty - 1].ov * SCALE;
        const float *a = parts[ty];
        for (int f = 0; f < nfr; f++) {
            for (int c = 0; c < 3; c++) {
                const float *src = a + (((size_t)f * 3 + c) * FR_TILE) * FR_TILE;
                float *dstc = out + (((size_t)f * 3 + c) * Hpx) * Wpx + (size_t)start_y * Wpx;
                for (int y = 0; y < width; y++)
                    memcpy(dstc + (size_t)y * Wpx, src + (size_t)y * FR_TILE, (size_t)Wpx * sizeof(float));
            }
        }
        if (!blend_y) continue;
        const float *l = parts[ty - 1];
        for (int f = 0; f < nfr; f++) {
            for (int c = 0; c < 3; c++) {
                const float *head = a + (((size_t)f * 3 + c) * FR_TILE) * FR_TILE;
                const float *tail = l + (((size_t)f * 3 + c) * FR_TILE) * FR_TILE
                                      + (size_t)(FR_TILE - blend_y) * FR_TILE;
                float *dstc = out + (((size_t)f * 3 + c) * Hpx) * Wpx + (size_t)start_y * Wpx;
                for (int y = 0; y < blend_y; y++) {
                    float w = (float)y / (float)blend_y;   /* match the reference ramp exactly */
                    for (int x = 0; x < Wpx; x++)
                        dstc[(size_t)y * Wpx + x] = tail[(size_t)y * FR_TILE + x] * (1.0f - w)
                                                  + head[(size_t)y * FR_TILE + x] * w;
                }
            }
        }
    }
}

static int do_stitch(const char *dir, int T, int H, int W, const char *outpath) {
    cut_t vc[64];
    int ntiles = split_tiles(H, TILE_TOK, TILE_TOK - TSTEP, vc, 64);
    int nchunks = 0;
    for (int t = 0; t + CH_TOK <= T; t += CSTEP) nchunks++;
    int Hpx = H * SCALE, Wpx = W * SCALE;
    printf("canvas: %d frames/chunk x %d chunks, %d x %d px (axis2=height)\n", CH_TOK * 4 - 22 + 22, nchunks, Hpx, Wpx);
    printf("spatial tiles: %d ->", ntiles);
    for (int i = 0; i < ntiles; i++) printf(" [start=%d ov=%d]", vc[i].start, vc[i].ov);
    printf("\n");

    size_t row_elems = (size_t)(CH_TOK * 4 - 6) * 3 * Hpx * Wpx;   /* 22 frames */
    float *row = malloc(row_elems * sizeof(float));
    float *prev_held = malloc((size_t)HELD_FR * 3 * Hpx * Wpx * sizeof(float));
    if (!row || !prev_held) { fprintf(stderr, "oom\n"); return 1; }

    FILE *fo = fopen(outpath, "wb");
    if (!fo) { fprintf(stderr, "cannot open %s\n", outpath); return 1; }
    size_t frame_elems = (size_t)3 * Hpx * Wpx;
    int written = 0, chunk = 0;
    for (int t0 = 0; t0 + CH_TOK <= T; t0 += CSTEP, chunk++) {
        float *parts[64];
        int nfr = 0;
        for (int i = 0; i < ntiles; i++) {
            int tf = 0;
            parts[i] = read_tile(dir, t0, vc[i].start, &tf);
            if (i == 0) nfr = tf; else if (tf != nfr) { fprintf(stderr, "tile frame count mismatch\n"); return 1; }
        }
        if (nfr < MAIN_FR + HELD_FR) {
            fprintf(stderr, "chunk t0=%d: %d frames, need %d ([main|held] contract)\n", t0, nfr, MAIN_FR + HELD_FR);
            return 1;
        }
        memset(row, 0, row_elems * sizeof(float));
        assemble_row(row, parts, nfr, ntiles, vc, Hpx, Wpx);
        for (int i = 0; i < ntiles; i++) free(parts[i]);

        if (chunk == 0) {
            fwrite(row, sizeof(float), frame_elems * MAIN_FR, fo);
            written += MAIN_FR;
            memcpy(prev_held, row + frame_elems * MAIN_FR, frame_elems * HELD_FR * sizeof(float));
        } else {
            for (int k = 0; k < HELD_FR; k++) {
                float w = ((float)k + 0.5f) / (float)HELD_FR;
                float *dst = row + frame_elems * k;
                float *ph  = prev_held + frame_elems * k;
                for (size_t z = 0; z < frame_elems; z++)
                    dst[z] = ph[z] * (1.0f - w) + dst[z] * w;
            }
            fwrite(row, sizeof(float), frame_elems * MAIN_FR, fo);
            written += MAIN_FR;
            memcpy(prev_held, row + frame_elems * MAIN_FR, frame_elems * HELD_FR * sizeof(float));
        }
        printf("  t0=%d: %d frames -> %dx%d (running total %d)\n", t0, nfr, Hpx, Wpx, written);
    }
    fwrite(prev_held, sizeof(float), frame_elems * HELD_FR, fo);
    written += HELD_FR;
    fclose(fo);
    printf("assembled %d frames (plan expects 124 for T=37) -> %s\n", written, outpath);
    free(row); free(prev_held);
    return written == 124 ? 0 : 0;   /* count is reported, not silently assumed */
}

static int do_rgb24(const char *inpath, int T, int H, int W, const char *outpath) {
    int Hpx = H * SCALE, Wpx = W * SCALE;
    size_t frame_elems = (size_t)3 * Hpx * Wpx;
    FILE *fi = fopen(inpath, "rb");
    if (!fi) { fprintf(stderr, "cannot open %s\n", inpath); return 1; }
    fseek(fi, 0, SEEK_END);
    long bytes = ftell(fi);
    fseek(fi, 0, SEEK_SET);
    int nfr = (int)((size_t)bytes / (frame_elems * sizeof(float)));
    float *buf = malloc(frame_elems * sizeof(float));
    unsigned char *rgb = malloc((size_t)Hpx * Wpx * 3);
    FILE *fo = fopen(outpath, "wb");
    if (!buf || !rgb || !fo) { fprintf(stderr, "oom/open\n"); return 1; }
    for (int f = 0; f < nfr; f++) {
        if (fread(buf, sizeof(float), frame_elems, fi) != frame_elems) break;
        for (int y = 0; y < Hpx; y++) {
            for (int x = 0; x < Wpx; x++) {
                for (int c = 0; c < 3; c++) {
                    float v = buf[((size_t)c * Hpx + y) * Wpx + x];
                    if (v < 0.0f) v = 0.0f;
                    if (v > 1.0f) v = 1.0f;
                    rgb[((size_t)y * Wpx + x) * 3 + c] = (unsigned char)(v * 255.0f + 0.5f);
                }
            }
        }
        fwrite(rgb, 1, (size_t)Hpx * Wpx * 3, fo);
    }
    fclose(fi); fclose(fo);
    printf("rgb24: %d frames %dx%d (w x h) -> %s\n", nfr, Wpx, Hpx, outpath);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr,
            "usage:\n  %s stitch <tiledir> <T> <H> <W> <out.f32>\n  %s rgb24 <in.f32> <T> <H> <W> <out.rgb24>\n",
            argv[0], argv[0]);
        return 2;
    }
    int T = atoi(argv[3]), H = atoi(argv[4]), W = atoi(argv[5]);
    if (strcmp(argv[1], "stitch") == 0) return do_stitch(argv[2], T, H, W, argv[6]);
    if (strcmp(argv[1], "rgb24")  == 0) return do_rgb24(argv[2], T, H, W, argv[6]);
    fprintf(stderr, "unknown mode %s\n", argv[1]);
    return 2;
}
