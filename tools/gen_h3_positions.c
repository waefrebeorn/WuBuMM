/* tools/gen_h3_positions.c — emit positions.txt in the H3 packed layout.
 *
 * Without this file the engine silently falls back to a 1-D token-index rotary basis and prints
 * "[H3] no packed positions ... legacy token-index RoPE (not parity)". The reference rule
 * (comfy/ldm/minimax/model.py, MiniMaxH3Model layout) is:
 *
 *   FRAME_PER_TOKEN = (1, 4, 4, 4, 4)          FRAME_RESCALE = 5/3
 *   video t spans   = FRAME_RESCALE * FRAME_PER_TOKEN[k % 5], exclusive-cumsum from cursor
 *   frame grid axes = ((i * ratio/n) + (1-ratio)/2) * 32,  ratio = dim/sqrt(h*w), n = dim/2
 *   audio rows      = t*2, channel-major: t = cursor + arange(t) twice,
 *                     w = w_low for the first t rows, w_high for the last t, h = 0
 *   text rows       = (i, 0, 0), i = 0..text_len-1, cursor starts at text_len
 *   segment order   = text, [refs], audio, video
 *
 * Usage:
 *   gen_h3_positions <outdir> <text_len> <audio_t> <latent_t> <latent_h> <latent_w>
 * Example (the 64x64 smoke run):
 *   gen_h3_positions D:/models/h3_q8_engine 16 4 4 4 4
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static const int FRAME_PER_TOKEN[5] = { 1, 4, 4, 4, 4 };
#define FRAME_RESCALE (5.0 / 3.0)

int main(int argc, char **argv)
{
    if (argc < 7) {
        fprintf(stderr, "usage: %s <outdir> <text_len> <audio_t> <latent_t> <latent_h> <latent_w>\n",
                argv[0]);
        return 1;
    }
    const int text_len = atoi(argv[2]);
    const int audio_t  = atoi(argv[3]);
    const int lt       = atoi(argv[4]);
    const int lh       = atoi(argv[5]);
    const int lw       = atoi(argv[6]);
    if (text_len <= 0 || audio_t < 0 || lt <= 0 || lh <= 0 || lw <= 0) {
        fprintf(stderr, "bad dimensions\n");
        return 1;
    }

    /* frame grid: 2x2 patch rows per latent frame, area-normalised */
    const double area = sqrt((double)lh * (double)lw);
    const int nh = lh / 2, nw = lw / 2;
    if (nh <= 0 || nw <= 0) { fprintf(stderr, "latent_h/w must be >= 2\n"); return 1; }
    const double rh = (double)lh / area, rw = (double)lw / area;
    double *ha = malloc((size_t)nh * sizeof(double));
    double *wa = malloc((size_t)nw * sizeof(double));
    if (!ha || !wa) return 1;
    for (int i = 0; i < nh; i++) ha[i] = ((double)i * (rh / nh) + (1.0 - rh) / 2.0) * 32.0;
    for (int i = 0; i < nw; i++) wa[i] = ((double)i * (rw / nw) + (1.0 - rw) / 2.0) * 32.0;

    char path[1024];
    snprintf(path, sizeof path, "%s/positions.txt", argv[1]);
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return 1; }

    /* text */
    for (int i = 0; i < text_len; i++) fprintf(f, "%.10f 0.0000000000 0.0000000000\n", (double)i);

    const double cursor = (double)text_len;

    /* audio: channel-major, w pinned to the grid extremes per stereo channel */
    const double w_low = wa[0], w_high = wa[nw - 1];
    for (int ch = 0; ch < 2; ch++) {
        const double wv = (ch == 0) ? w_low : w_high;
        for (int k = 0; k < audio_t; k++)
            fprintf(f, "%.10f 0.0000000000 %.10f\n", cursor + (double)k, wv);
    }

    /* video: t advances by the rescaled per-token span, frame rows inner */
    double t = cursor;
    for (int k = 0; k < lt; k++) {
        for (int i = 0; i < nh; i++)
            for (int j = 0; j < nw; j++)
                fprintf(f, "%.10f %.10f %.10f\n", t, ha[i], wa[j]);
        t += FRAME_RESCALE * (double)FRAME_PER_TOKEN[k % 5];
    }
    fclose(f);

    const long rows = (long)text_len + 2L * audio_t + (long)lt * nh * nw;
    printf("positions.txt: %ld rows -> %s  (text %d, audio %d, video %ld)\n",
           rows, path, text_len, audio_t * 2, (long)lt * nh * nw);
    printf("  frame grid h: %.4f..%.4f (%d)  w: %.4f..%.4f (%d)\n",
           ha[0], ha[nh - 1], nh, wa[0], wa[nw - 1], nw);
    free(ha);
    free(wa);
    return 0;
}
