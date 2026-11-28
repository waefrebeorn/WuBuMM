/*
 * wubumm_h3_audio_dec.c - WuBuMM engine: H3 audio VAE decoder (BigVGAN).
 * C11. dec_in_proj -> conv_pre -> 7x[upsample -> AMP blocks] -> activation_post -> conv_post.
 *
 * Architecture (from MiniMax-H3 diffusers reference):
 *   latent[32] -> dec_in_proj -> 2048
 *   -> conv_pre(2048->1024, k=7)
 *   -> 7 upsample stages: rates=(5,5,2,2,2,2,2), kernels=(9,9,4,4,4,4,4)
 *     each stage: transposed_conv -> 3x AMP blocks (kernels 3,7,11; dilations 1,3,5)
 *   -> activation_post (SnakeBeta with anti-aliased up/down)
 *   -> conv_post(8->1, k=7) -> clamp[-1,1]
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include "wubumm_h3_conv.h"
#include "wubumm_h3_snake.h"
#include "wubumm_h3_audio_dec.h"   /* single source of truth for the structs */

/* ---- Weight loading helper ---- */
static const float *load_w(const char *dir, const char *name, int count) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); return NULL; }
    float *buf = (float *)malloc(count * sizeof(float));
    fread(buf, sizeof(float), count, f);
    fclose(f);
    return buf;
}

/* ---- AMP Block: parallel dilated conv pairs with alias-free SnakeBeta ---- */
/* h3_amp_block_t / h3_resunit_t / h3_audio_decoder_t come from the header. */


/* ---- Forward declarations ---- */
static void h3_amp_block_forward(h3_amp_block_t *blk, const float *x, float *y,
                                  float *tmp1, float *tmp2, int T);
static void h3_resunit_forward(h3_resunit_t *ru, const float *x, float *y, int T);


/* env-gated rms probe: where does the signal explode? */
static void h3a_probe(const char *tag, const float *v, int n) {
    if (!getenv("H3_AUDIO_TRACE")) return;
    double ss = 0; float mn = 1e30f, mx = -1e30f;
    for (int i = 0; i < n; i++) { ss += (double)v[i]*v[i]; if (v[i]<mn) mn=v[i]; if (v[i]>mx) mx=v[i]; }
    fprintf(stderr, "    [rms] %-16s n=%-8d rms %-10.4f range [%.3f, %.3f]\n",
            tag, n, sqrt(ss / (n ? n : 1)), mn, mx);
}

/* ---- AMP Block forward ---- */
static void h3_amp_block_forward(h3_amp_block_t *blk, const float *x, float *y,
                                  float *tmp1, float *tmp2, int T) {
    int C = blk->channels;
    int num_kernels = 3;

    /* Sum of all kernel paths */
    memset(y, 0, (size_t)C * T * sizeof(float));

    for (int k = 0; k < num_kernels; k++) {
        int ksize = blk->kernels[k];
        int dil = blk->dilations[k];
        int pad = (ksize * dil - dil) / 2;

        /* SnakeBeta activation with anti-aliased resampling */
        int act_idx = k * 2;
        h3_alias_free_activation(x, tmp1, C, T,
                                  blk->act_alpha[act_idx], blk->act_beta[act_idx],
                                  2, 12);
        /* An anti-aliased activation is LENGTH-PRESERVING: it upsamples internally and
         * downsamples back. The old code then ran the convs at T*2, reading past the valid
         * samples of the buffer (uninitialised memory -> 1e35). Everything in the block is at T. */
        int T_up = T;
        if (getenv("H3_AUDIO_TRACE"))
            fprintf(stderr, "      [blk] k=%d ksize=%d dil=%d pad=%d act=%p alpha=%p beta=%p\n",
                    k, ksize, dil, pad, (void*)x, (void*)blk->act_alpha[act_idx],
                    (void*)blk->act_beta[act_idx]);

        if (getenv("H3_AUDIO_TRACE")) fprintf(stderr, "      [blk] act ok, conv1 next (C=%d T_up=%d w=%p wg=%p b=%p)\n", C, T_up, (void*)blk->c1_w[k], (void*)blk->c1_wg[k], (void*)blk->c1_b[k]);
        if (getenv("H3_AUDIO_TRACE")) h3a_probe("  act0", tmp1, C * T_up);
        /* Dilated conv1 */
        h3_conv1d_weight_norm_forward(tmp1, blk->c1_w[k], blk->c1_wg[k],
                                       blk->c1_b[k], tmp2, C, C, ksize, 1,
                                       pad, 1, T_up, dil);

        if (getenv("H3_AUDIO_TRACE")) h3a_probe("  conv1", tmp2, C * T_up);
        /* SnakeBeta activation 2 */
        int act_idx2 = k * 2 + 1;
        h3_alias_free_activation(tmp2, tmp1, C, T_up,
                                  blk->act_alpha[act_idx2], blk->act_beta[act_idx2],
                                  2, 12);

        if (getenv("H3_AUDIO_TRACE")) h3a_probe("  act1", tmp1, C * T_up);
        /* Conv2 (dilation=1) */
        int pad2 = (ksize - 1) / 2;
        h3_conv1d_weight_norm_forward(tmp1, blk->c2_w[k], blk->c2_wg[k],
                                       blk->c2_b[k], tmp2, C, C, ksize, 1,
                                       pad2, 1, T_up, 1);

        if (getenv("H3_AUDIO_TRACE")) h3a_probe("  conv2", tmp2, C * T_up);
        /* conv2 output is already at length T (the anti-aliasing lives inside the
         * activation), and BigVGAN SUMS the three dilated paths - it does not average them.
         * The old trailing h3_downsample halved the length and then y[i] was read as if it had
         * not, which is another out-of-bounds read. */
        if (getenv("H3_AUDIO_TRACE"))
            fprintf(stderr, "      [acc] k=%d tmp2[0..3]=%.6g %.6g %.6g %.6g | y[0..3]=%.6g %.6g %.6g %.6g | C*T=%d\n",
                    k, tmp2[0], tmp2[1], tmp2[2], tmp2[3], y[0], y[1], y[2], y[3], C * T);
        for (int i = 0; i < C * T; i++) y[i] += tmp2[i];
    }

    if (getenv("H3_AUDIO_TRACE")) {
        h3a_probe("  sum(paths)", y, C * T);
        int bad = -1; float badv = 0;
        for (int i = 0; i < C * T; i++) if (fabsf(y[i]) > 1e6f) { bad = i; badv = y[i]; break; }
        fprintf(stderr, "      [diag] first |y|>1e6 at i=%d (of %d) value=%g  -> ch=%d t=%d\n",
                bad, C * T, badv, bad >= 0 ? bad / T : -1, bad >= 0 ? bad % T : -1);
    }
    /* Residual add */
    for (int i = 0; i < C * T; i++) y[i] += x[i];
    if (getenv("H3_AUDIO_TRACE")) h3a_probe("  +residual", y, C * T);
}


/* ---------------------------------------------------------------------------------------------
 * LATENT DENORMALISATION - the step the decoder never had.
 *
 * Wan2GP models/minimax_h3/audio_vae.py, MiniMaxH3AudioVAE.decode():
 *     mean = self._latents_mean.view(1, -1, 1)
 *     std  = self._latents_std.view(1, -1, 1)
 *     waveform = super().decode(latents * std + mean, ...)
 * so the audio latent is stored NORMALISED and must be denormalised before dec_in_proj.
 * This decoder fed the raw latent straight in, the same omission that was found in the video
 * VAE - and the same class of silent failure: the waveform still comes out, just wrong.
 * Constants are Wan2GP's LATENTS_MEAN / LATENTS_STD verbatim (32 latent channels).
 * H3_AUDIO_NO_DENORM=1 reproduces the old behaviour for comparison.
 * ------------------------------------------------------------------------------------------- */
static const float H3A_MEAN[32] = {
    -0.020211687488382354f, 0.38764664799505022f, -0.043982797991867668f, -0.28591514936373003f,
    0.081796862145616711f, -0.35782641352446604f, 0.040623809960919084f, -0.015525345019566039f,
    -0.223362481667332f, 0.18210068425090911f, 0.2941778783780663f, -0.079011676019708849f,
    -0.056815072777200999f, -0.36990282218600951f, -0.31616315591624855f, 0.59059513774253913f,
    -0.052139568068853864f, 0.013673160263486295f, -0.036916478646305768f, 0.097326606532981627f,
    -0.33946623287884981f, -0.30685677538541667f, -0.24504598907458763f, -0.034698524462007344f,
    0.028680321847675379f, -0.21217779266454084f, -0.1678263169941987f, 0.32212878890406138f,
    -0.1223055851554907f, 0.43566049281284641f, -0.050259920223625298f, 0.39792583762117972f,
};
static const float H3A_STD[32] = {
    1.6895524230479284f, 2.76263727217653f, 1.7945344281264435f, 1.6801681847309828f,
    1.6390226546605453f, 2.7788298348882177f, 1.7659090095747236f, 1.6199757612137327f,
    2.6336525640336896f, 1.8539356672817833f, 2.5056497896915633f, 1.811019237886178f,
    1.9579657790720237f, 1.6685498243529284f, 1.4922469314453364f, 3.2986701980673732f,
    1.9491804496832168f, 1.8720003270431442f, 1.8334080103291832f, 1.6488070416529093f,
    1.6176957696319716f, 1.9131449234774398f, 1.5695245398428617f, 1.6943659940418612f,
    1.8318420762504692f, 1.5540637421583379f, 1.9344930328968526f, 1.599198216109855f,
    1.718045989838149f, 1.6307219190837705f, 1.8661226051202384f, 1.5613768203168363f,
};

/* ---------------------------------------------------------------------------------------------
 * Public single-block entry, for diffing one AMP block against the reference. Allocates its own
 * scratch so callers cannot alias it into the block's input/output.
 * ------------------------------------------------------------------------------------------- */
void h3_amp_block_forward_public(h3_amp_block_t *blk, const float *x, float *y, int T) {
    const size_t n = (size_t)blk->channels * (size_t)T;
    float *t1 = (float *)malloc(n * sizeof(float));
    float *t2 = (float *)malloc(n * sizeof(float));
    if (!t1 || !t2) { free(t1); free(t2); return; }
    h3_amp_block_forward(blk, x, y, t1, t2, T);
    free(t1); free(t2);
}

/* ---- Full decoder forward ---- */
int h3_audio_decode(h3_audio_decoder_t *dec, const float *latent, float *audio,
                    int num_latent_frames) {
    if (!dec || !latent || !audio || num_latent_frames <= 0) return 0;

    int T = num_latent_frames;

    /* Denormalise the latent before dec_in_proj (see H3A_MEAN/H3A_STD above). */
    float *z = (float *)malloc((size_t)32 * T * sizeof(float));
    if (!z) return 0;
    {
        const int denorm = getenv("H3_AUDIO_NO_DENORM") ? 0 : 1;
        for (int t = 0; t < T; t++) {
            for (int c = 0; c < 32; c++) {
                const float v = latent[(size_t)t * 32 + c];
                z[(size_t)t * 32 + c] = denorm ? v * H3A_STD[c] + H3A_MEAN[c] : v;
            }
        }
    }

    float *x = (float *)malloc((size_t)2048 * T * 128 * sizeof(float)); /* workspace */
    float *tmp1 = (float *)malloc((size_t)2048 * T * 128 * sizeof(float));
    float *tmp2 = (float *)malloc((size_t)2048 * T * 128 * sizeof(float));
    /* tmp3 is a DEDICATED scratch for the AMP blocks. Previously the block was called as
     * (in=next, out=cur, scratch=x, scratch=tmp1) while cur == buf == tmp1 for the first
     * stages, so it wrote its output over its own scratch - aliasing that segfaulted on the
     * reference fixture. Never let a scratch alias cur/next. */
    float *tmp3 = (float *)malloc((size_t)2048 * T * 128 * sizeof(float));
    if (!x || !tmp1 || !tmp2 || !tmp3) { free(z); free(x); free(tmp1); free(tmp2); free(tmp3); return 0; }

    /* dec_in_proj: 32 -> 2048 */
    h3_conv1d_forward(z, dec->dec_in_w, dec->dec_in_b, x, 32, 2048, 1, 1, 0, 1, T);
    free(z);

    h3a_probe("dec_in_proj", x, 2048 * T);
    /* conv_pre: 2048 -> 1024, k=7 */
    int T_pre = T;
    float *buf = tmp1;
    h3_conv1d_weight_norm_forward(x, dec->conv_pre_w, dec->conv_pre_wg,
                                   dec->conv_pre_b, buf, 2048, 1024, 7, 1, 3, 1, T_pre, 1);

    /* 7 upsample stages */
    float *cur = buf;
    float *next = tmp2;

    for (int s = 0; s < 7; s++) {
        int C = dec->stages[s].channels;
        int rate = dec->stages[s].rate;
        int ksize = dec->stages[s].kernel;
        int T_in = T_pre;
        int T_out = T_in * rate;

        if (getenv("H3_AUDIO_TRACE"))
            fprintf(stderr, "  [dec] stage %d: C=%d rate=%d k=%d T_in=%d T_out=%d\n",
                    s, C, rate, ksize, T_in, T_out);
        /* Upsample: transposed conv */
        h3_conv_transpose1d_forward(cur, dec->stages[s].up_w, dec->stages[s].up_b,
                                     next, (s == 0) ? 1024 : dec->stages[s-1].channels,
                                     C, ksize, rate, (ksize - rate) / 2, T_in);

        h3a_probe("upsampled", next, C * T_out);
        /* 3 AMP blocks */
        for (int b = 0; b < 3; b++) {
            if (getenv("H3_AUDIO_TRACE"))
                fprintf(stderr, "    [dec] block %d (k=%d) out=%p scratch=%p C=%d T=%d\n",
                        b, dec->stages[s].blocks[b].kernels[0], (void*)cur, (void*)x,
                        dec->stages[s].blocks[b].channels, T_out);
            /* in = cur, out = next, THEN swap: the old order wrote into cur and then swapped
             * cur onto next, so cur ended up pointing at the block's INPUT and every block's
             * output was discarded (the probe showed "after block" identical to "upsampled"). */
            h3_amp_block_forward(&dec->stages[s].blocks[b], cur, next, x, tmp3, T_out);
            float *swap = cur; cur = next; next = swap;
            h3a_probe("  after block", cur, C * T_out);
        }

        T_pre = T_out;
    }

    /* activation_post: SnakeBeta with anti-aliased resampling */
    h3_alias_free_activation(cur, next, 8, T_pre, dec->post_alpha, dec->post_beta, 2, 12);

    /* conv_post: 8 -> 1, k=7 */
    int T_out = T_pre;
    h3_conv1d_weight_norm_forward(next, dec->conv_post_w, dec->conv_post_wg,
                                   NULL, audio, 8, 1, 7, 1, 3, 1, T_out, 1);

    /* Clamp to [-1, 1] */
    for (int i = 0; i < T_out; i++) {
        if (audio[i] < -1.0f) audio[i] = -1.0f;
        else if (audio[i] > 1.0f) audio[i] = 1.0f;
    }

    free(x); free(tmp1); free(tmp2); free(tmp3);
    return T_out;
}
