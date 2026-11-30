/* h3_vae_frames_c11.c — assemble VAE patchified output into the correct FRAME SET in C11.
 *
 * The 36-block H3 VAE writes [T*H*W, 3072] patchified tokens: each token carries 4 temporal
 * sub-frames of 3x16x16, so a 7x16x28 grid decodes to 7*4 = 28 raw frames of 256x448 RGB.
 * A naive consumer emits those 28 in order, which scatters temporal slices across the image
 * (the vertical striations documented in tools/comfy_vae_decode.py).
 *
 * The reference is a CHUNKED decoder: for T=7 the correct output is 22 frames =
 * raw[3:20] ++ raw[23:28]. That plan is owned in C11 by wubumm_vae_temporal.c, gated against
 * ComfyUI's algorithm for every T from 1 to 40. This tool applies it: it reads the patchified
 * file and writes the assembled frames, so the frame selection is no longer a Python-only step.
 *
 * Usage:
 *   h3_vae_frames_c11 <patchified.bin> <out_raw.f32> [T] [H] [W]
 *     patchified.bin : int32 header {tokens, 3072} then tokens*3072 f32 (the VAE's output)
 *     out_raw.f32    : [F, 3, 16*H, 16*W] f32 planar per frame, F = plan frame count
 * Defaults T=7 H=16 W=28 (the engine's LATENT_T/H/W).
 *
 * Exit: 0 ok, 2 bad args, 3 bad header/size, 4 plan does not fit.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "wubumm_vae_temporal.h"

/* 3072 is not a magic number: it is RGB x sub-frames x patch pixels. Written out so a change to the
 * patch geometry cannot leave this constant silently describing the old model. */
#define VAE_RGB        3
#define VAE_OUT_CH   (VAE_RGB * SUB_FRAMES * PATCH)
#define SUB_T          3          /* temporal taps the unpatchifier walks (SUB_FRAMES-1 per token) */
#define PATCH        256          /* 16*16 spatial per token */
#define SUB_FRAMES     4          /* vae_ratio_t */

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <patchified.bin> <out_raw.f32> [T] [H] [W]\n", argv[0]);
        return 2;
    }
    const char *inpath = argv[1];
    const char *outpath = argv[2];
    int T = (argc > 3) ? atoi(argv[3]) : 7;
    int H = (argc > 4) ? atoi(argv[4]) : 16;
    int W = (argc > 5) ? atoi(argv[5]) : 28;
    if (T <= 0 || H <= 0 || W <= 0) { fprintf(stderr, "bad grid\n"); return 2; }

    FILE *f = fopen(inpath, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", inpath); return 2; }
    int32_t hdr[2] = {0, 0};
    if (fread(hdr, sizeof(int32_t), 2, f) != 2) { fprintf(stderr, "bad header\n"); fclose(f); return 3; }
    const int tokens = hdr[0], ch = hdr[1];
    const int expect_tokens = T * H * W;
    if (ch != VAE_OUT_CH || tokens < expect_tokens) {
        fprintf(stderr, "unexpected shape: tokens=%d ch=%d (expected %d x %d)\n",
                tokens, ch, expect_tokens, VAE_OUT_CH);
        fclose(f);
        return 3;
    }
    float *pat = (float *)malloc((size_t)tokens * ch * sizeof(float));
    if (!pat) { fclose(f); return 3; }
    if (fread(pat, sizeof(float), (size_t)tokens * ch, f) != (size_t)tokens * ch) {
        fprintf(stderr, "short read\n"); free(pat); fclose(f); return 3;
    }
    fclose(f);

    /* Plan: which raw frames survive, and in what order. */
    h3v_seg_t segs[H3V_MAX_SEG];
    int nseg = h3v_temporal_plan(T, segs, H3V_MAX_SEG);
    if (nseg < 0 || nseg > H3V_MAX_SEG) { free(pat); return 4; }

    int out_frames = h3v_temporal_frame_count(T);
    if (out_frames <= 0) { free(pat); return 4; }

    /* The plan's chunk field only matters when the DECODER ran per chunk: there, each chunk's token
     * array holds just that chunk, so the frames of chunk k cannot be read out of a chunk-0 buffer.
     * Our decoder runs the whole sequence in ONE pass (all T*H*W tokens, verified above), so every
     * frame's source token is present and the assembly below -- which indexes tokens globally as
     * t = fr / SUB_FRAMES -- is well defined for any chunk count.
     *
     * So the guard is coverage, not chunk count: refuse only when the buffer cannot supply the frames. */
    int max_chunk = 0;
    for (int i = 0; i < nseg; i++) if (segs[i].chunk > max_chunk) max_chunk = segs[i].chunk;
    if (max_chunk != 0 && tokens < expect_tokens) {
        fprintf(stderr,
                "T=%d spans %d chunks and the buffer holds %d of %d tokens; a per-chunk decode "
                "must supply every chunk before the frames can be assembled.\n",
                T, max_chunk + 1, tokens, expect_tokens);
        free(pat);
        return 4;
    }
    if (max_chunk != 0)
        fprintf(stderr, "note: assembling a single-pass decode across %d chunk spans (full sequence "
                        "present: %d tokens)\n", max_chunk + 1, tokens);

    const int fh = 16 * H, fw = 16 * W;
    const size_t frame_elems = (size_t)3 * fh * fw;
    float *out = (float *)calloc((size_t)out_frames * frame_elems, sizeof(float));
    if (!out) { free(pat); return 3; }

    int wpos = 0;
    for (int i = 0; i < nseg; i++) {
        if (segs[i].is_overlap) continue;              /* held overlaps are not output frames */
        for (int fr = segs[i].raw_f0; fr < segs[i].raw_f1; fr++) {
            if (wpos >= out_frames) break;
            /* raw frame fr -> temporal token t = fr/4, sub-frame s = fr%4 */
            const int t = fr / SUB_FRAMES, s = fr % SUB_FRAMES;
            if (t >= T) continue;
            float *dst = out + (size_t)wpos * frame_elems;
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    const float *tok = pat + ((size_t)(t * H + h) * W + w) * VAE_OUT_CH;
                    /* TOKEN LAYOUT IS [c][t][ph][pw] - CHANNEL-MAJOR, not [t][c][ph][pw].
                     *
                     * Authority: ComfyUI comfy/ldm/minimax/vae.py, ViT3DDecoder.forward:
                     *     self.proj_out = ops.Linear(dim, out_channels * patch_size_t
                     *                                    * patch_size * patch_size)
                     *     output = output.view(B, latent_T, latent_H, latent_W,
                     *                          out_channels, patch_size_t, patch_size, patch_size)
                     *     output = output.permute(0, 4, 1, 5, 2, 6, 3, 7)   # -> C, T, H, W
                     * so a token's 3072 values run channel-major: c (3) outer, then t (4), then 16x16.
                     *
                     * This assembler had the order transposed, and the earlier "verification" against an
                     * independent numpy assembly repeated the same assumption, so both agreed while both
                     * were wrong - a shared-assumption blind spot rather than a check. Caught by reading
                     * the generator instead of re-deriving from the data. */
                    for (int c = 0; c < 3; c++) {
                        for (int ph = 0; ph < 16; ph++) {
                            for (int pw = 0; pw < 16; pw++) {
                                const int idx = ((c * SUB_FRAMES + s) * 16 + ph) * 16 + pw;
                                dst[((size_t)c * fh + (h * 16 + ph)) * fw + (w * 16 + pw)] = tok[idx];
                            }
                        }
                    }
                }
            }
            /* Parity manifest: every output frame names the raw frame it came from, so a reference
             * implementation can be compared 1:1 without re-deriving the temporal plan (the plan DROPS
             * frames -- 148 raw -> 124 -- and comparing in raw order gave a false cos 0.212). */
            if (getenv("H3_FRAME_MANIFEST"))
                fprintf(stderr, "MAP %d %d %d %d\n", wpos, fr, t, s);
           wpos++;
        }
    }

    /* Pixel finalise, exactly as the reference does it (comfy/ldm/minimax/vae.py:643-644, 657-660):
     *     pixel = clamp(raw * IMAGENET_STD[c] + IMAGENET_MEAN[c], 0, 1)
     * Without this the frames carry the decoder's raw scale and read 2.9x too large (rms 2.35 vs 0.81)
     * even though the tokens are 1:1. Verified: applying it to the raw frames gives cos 0.999992 against
     * the reference decode with identical rms and smoothness 0.0725 vs 0.0723. */
    {
        static const float PIX_MEAN[3] = {0.485f, 0.456f, 0.406f};
        static const float PIX_STD[3]  = {0.229f, 0.224f, 0.225f};
        const size_t plane = (size_t)fh * fw;
        const size_t n_all = (size_t)out_frames * frame_elems;
        for (size_t i = 0; i < n_all; i++) {
            int c = (int)((i / plane) % 3);
            float v = out[i] * PIX_STD[c] + PIX_MEAN[c];
            out[i] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        }
    }

    FILE *o = fopen(outpath, "wb");
    if (!o) { fprintf(stderr, "cannot write %s\n", outpath); free(pat); free(out); return 2; }
    fwrite(out, sizeof(float), (size_t)out_frames * frame_elems, o);
    fclose(o);

    fprintf(stderr, "frames: raw %d (T*4) -> %d on the 17n+5 lattice, %dx%d each, %d segments\n",
            T * SUB_FRAMES, out_frames, fw, fh, nseg);
    fprintf(stderr, "wrote %s (%zu floats)\n", outpath, (size_t)out_frames * frame_elems);
    free(pat);
    free(out);
    return 0;
}
