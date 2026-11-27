/* h3_decode.c — turn the engine's latent dump into images.
 *
 * The DiT writes build/*.bin as int32 header {seq, C} followed by seq*C floats in
 * TOKEN-MAJOR order: data[(t*H + h)*W + w)*C + c]. The TAE decoder wants per-frame NCHW
 * [C][H][W], so this tool does the transpose and then decodes each frame.
 *
 * This is the missing link in the pipeline: before it, the engine produced latents and stopped.
 *
 * usage:
 *   h3_decode <latent.bin> [outdir] [--t N --h N --w N] [--cpu] [--f32 out.bin]
 *
 * Defaults are the engine's own LATENT_T/H/W (7/16/28), and they are cross-checked against the
 * file's own seq count, so a mismatch is reported rather than silently decoding garbage.
 */
#include "../src/tae_gpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef TAE_CKPT_DEFAULT
#define TAE_CKPT_DEFAULT "build/taeh3_kijai.safetensors"
#endif

static double now_sec(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <latent.bin> [outdir] [--t N --h N --w N] [--cpu]\n", argv[0]);
        return 2;
    }
    const char *infile = argv[1];
    const char *outdir = "build/frames";
    int T = 7, H = 16, W = 28;   /* the engine's LATENT_T / LATENT_H / LATENT_W */
    int use_cpu = 0;
    int max_frames = 1 << 30;
    int ramp_input = 0;     /* smooth ramp: a correct decode is a smooth gradient */
    float fill_value = 0.0f;
    int random_input = 0;   /* feed a synthetic latent: a decoder bug would show up as structure
                             * that cannot possibly appear in noise */   /* --max N limits work, handy for a slow CPU cross-check */
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--cpu")) use_cpu = 1;
        else if (!strcmp(argv[i], "--t") && i + 1 < argc) T = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--h") && i + 1 < argc) H = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--w") && i + 1 < argc) W = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max") && i + 1 < argc) max_frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--random")) random_input = 1;
        else if (!strcmp(argv[i], "--fill") && i + 1 < argc) fill_value = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--ramp")) ramp_input = 1;
        else outdir = argv[i];
    }

    FILE *f = fopen(infile, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", infile); return 1; }
    int hdr[2] = {0, 0};
    if (fread(hdr, sizeof(int), 2, f) != 2) { fprintf(stderr, "short header\n"); fclose(f); return 1; }
    const int seq = hdr[0], C = hdr[1];

    const long want = (long)seq * C;
    float *data = malloc((size_t)want * sizeof(float));
    if (!data) { fprintf(stderr, "out of memory\n"); fclose(f); return 1; }
    const size_t got = fread(data, sizeof(float), (size_t)want, f);
    fclose(f);
    if ((long)got != want) {
        fprintf(stderr, "short data: %zu of %ld floats\n", got, want);
        return 1;
    }

    printf("latent: seq=%d C=%d (%zu floats, %.2f MB)\n", seq, C, got,
           (double)got * sizeof(float) / 1048576.0);

    /* Cross-check the assumed grid against the file's own token count. */
    if ((long)T * H * W != (long)seq) {
        fprintf(stderr, "GRID MISMATCH: %d*%d*%d = %ld but the file says seq=%d.\n"
                        "Pass --t/--h/--w to match the file.\n", T, H, W, (long)T * H * W, seq);
        return 1;
    }

    tae_t *tae = tae_open(TAE_CKPT_DEFAULT);
    if (!tae) {
        fprintf(stderr, "cannot open TAE checkpoint %s\n", TAE_CKPT_DEFAULT);
        return 1;
    }
    if (tae_in_channels(tae) != C) {
        fprintf(stderr, "TAE wants %d latent channels, file has %d\n", tae_in_channels(tae), C);
        return 1;
    }

    const int ratio = tae_upsample_ratio(tae);
    const int OH = H * ratio, OW = W * ratio;
    const size_t frame_in = (size_t)C * (size_t)H * (size_t)W;
    const size_t frame_out = 3u * (size_t)OH * (size_t)OW;

    wubumm_vk_ctx_t *ctx = use_cpu ? NULL : wubumm_vk2_create();
    if (!use_cpu && !ctx) { fprintf(stderr, "no Vulkan context (use --cpu)\n"); return 1; }
    if (ctx) printf("device: %s\n", wubumm_vk_device_name(ctx));

    printf("decoding %d frame(s) of %dx%d from %dx%d latent (%dx upscale)\n\n",
           T, OW, OH, W, H, ratio);

    float *nchw = malloc(frame_in * sizeof(float));
    float *rgb = malloc(frame_out * sizeof(float));
    unsigned char *px = malloc(frame_out);
    if (!nchw || !rgb || !px) { fprintf(stderr, "out of memory\n"); return 1; }

    /* Output path for the first frame; the rest are numbered. */
    char path[512];
    double t_total = 0.0;
    if (max_frames < T) T = max_frames;
    for (int t = 0; t < T; t++) {
        /* token-major -> NCHW for this frame */
        for (int c = 0; c < C; c++)
            for (int h = 0; h < H; h++)
                for (int w = 0; w < W; w++) {
                    const size_t tok = ((size_t)t * H + h) * W + w;
                    nchw[((size_t)c * H + h) * W + w] = data[tok * C + c];
                }

        if (ramp_input) {
            /* known answer: convs and upsampling are linear/pointwise, so a ramp decodes to a
             * smooth gradient. Any repetition here is a decode bug, full stop. */
            for (int c = 0; c < C; c++)
                for (int h = 0; h < H; h++)
                    for (int w = 0; w < W; w++)
                        nchw[((size_t)c * H + h) * W + w] =
                            (float)w / (float)(W - 1) * 2.0f - 1.0f;
        } else if (fill_value != 0.0f) {
            /* known answer: a constant latent must give a constant image */
            for (size_t i = 0; i < frame_in; i++) nchw[i] = fill_value;
        } else if (random_input) {
            unsigned r = 12345u + (unsigned)t;
            for (size_t i = 0; i < frame_in; i++) {
                r = r * 1664525u + 1013904223u;
                nchw[i] = ((float)(r >> 8) / 16777216.0f - 0.5f) * 8.0f;
            }
        }

        const double t0 = now_sec();
        int rc;
        if (use_cpu) {
            rc = tae_decode_frame(tae, nchw, H, W, rgb);
        } else {
            char err[256] = {0};
            rc = tae_gpu_decode(ctx, tae, nchw, H, W, rgb, err, sizeof(err));
            if (rc != 0) fprintf(stderr, "frame %d: %s\n", t, err[0] ? err : "(no message)");
        }
        const double dt = now_sec() - t0;
        t_total += dt;
        if (rc != 0) return 1;

        /* Interleave. The decoder emits PLANAR [3][H][W]; PPM wants RGBRGB... Writing planar
         * bytes straight into a P6 file produced an image that looked like three repeated
         * columns - which is exactly what three planes side by side look like - and cost a
         * detour chasing a decoder bug that did not exist. A horizontal ramp latent is the
         * test that exposes it: the decode is monotonic, the rendering was not. */
        const size_t plane = (size_t)OH * (size_t)OW;
        for (size_t i = 0; i < plane; i++) {
            for (int c = 0; c < 3; c++) {
                double v = rgb[(size_t)c * plane + i];
                if (!(v > 0.0)) v = 0.0;  /* NaN-safe: NaN fails the test and becomes 0 */
                if (v > 1.0) v = 1.0;
                px[i * 3 + (size_t)c] = (unsigned char)(v * 255.0 + 0.5);
            }
        }

        snprintf(path, sizeof(path), "%s/frame_%03d.ppm", outdir, t);
        FILE *o = fopen(path, "wb");
        if (!o) { fprintf(stderr, "cannot write %s (does %s exist?)\n", path, outdir); return 1; }
        fprintf(o, "P6\n%d %d\n255\n", OW, OH);
        fwrite(px, 1, frame_out, o);
        fclose(o);

        printf("  frame %d/%d  %7.1f ms  -> %s\n", t + 1, T, dt * 1000.0, path);
    }

    printf("\ntotal decode %.1f ms (%.1f ms/frame, %s)\n",
           t_total * 1000.0, t_total * 1000.0 / (double)T, use_cpu ? "CPU" : "GPU");

    if (ctx) wubumm_vk2_destroy(ctx);
    tae_close(tae);
    free(nchw); free(rgb); free(px); free(data);
    return 0;
}
