/* c_h3_audio_st.c — C11 audio-VAE parity harness bound DIRECTLY to the safetensors.
 *
 * The old harness (c_h3_audio_dec_engine.c) loaded pre-dumped .bin weights with sizes that
 * cannot be right (C floats for C_out x C_in x K kernels) and its inputs are gone. This one
 * reads MiniMax-H3-audio_vae_fp32.safetensors through wubumm_st_* and fills h3_audio_decoder_t
 * using the map in docs/AUDIO_C_HARNESS_MAP.md.
 *
 * Latent fixture: build/audio_latent_synth.bin - [84, 32] with an int32 {rows, cols} header,
 * channel-major: 2 audio channels x 42 frames x 32 latent channels. Reference waveform:
 * build/audio_ref_synth.f32 from tools/h3_ref_audiovae.py (Wan2GP's own model).
 *
 * Usage: c_h3_audio_st.exe <ckpt.safetensors> <latent.bin> <out.f32>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "wubumm_safetensors.h"
#include "wubumm_h3_audio_dec.h"

#define NSTAGE H3_AUDIO_NUM_STAGES          /* 7 */
#define HID_PRE 1024                        /* conv_pre out */
#define HID_IN  2048                        /* dec_in_proj out */

/* weight_norm(dim=0): g indexes dim 0 of v, norm over every other axis. */
static float *fold_dim0(const float *v, const float *g, int d0, int rest, int k) {
    float *w = (float *)malloc((size_t)d0 * rest * k * sizeof(float));
    if (!w) return NULL;
    for (int i = 0; i < d0; i++) {
        const float *row = v + (size_t)i * rest * k;
        double ss = 0.0;
        for (int j = 0; j < rest * k; j++) ss += (double)row[j] * row[j];
        double nrm = sqrt(ss);
        if (nrm < 1e-12) nrm = 1e-12;
        const float s = (float)(g[i] / nrm);
        for (int j = 0; j < rest * k; j++) w[(size_t)i * rest * k + j] = row[j] * s;
    }
    return w;
}

static float *take(wubumm_st_t *st, const char *name, int64_t want, int64_t *got) {
    float *p = wubumm_st_get_f32(st, name, got);
    if (!p) { fprintf(stderr, "MISSING tensor: %s\n", name); return NULL; }
    if (want > 0 && *got != want) {
        fprintf(stderr, "SIZE MISMATCH %s: got %lld want %lld\n", name,
                (long long)*got, (long long)want);
        free(p);
        return NULL;
    }
    return p;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <ckpt.safetensors> <latent.bin> <out.f32> [--no-denorm]\n"
                        "       %s <ckpt.safetensors> --block <in.bin> <stage> <block> <out.bin>\n",
                argv[0], argv[0]);
        return 2;
    }
    setvbuf(stdout, NULL, _IONBF, 0);   /* unbuffered: a segfault must not eat the progress */
    const int no_denorm = (argc > 4 && !strcmp(argv[4], "--no-denorm"));
    if (no_denorm) { /* the C decoder reads this itself */ }
#ifdef _MSC_VER
    if (no_denorm) _putenv("H3_AUDIO_NO_DENORM=1");
#else
    if (no_denorm) setenv("H3_AUDIO_NO_DENORM", "1", 1);
#endif

    wubumm_st_t *st = wubumm_st_open(argv[1]);
    if (!st) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }

    static h3_audio_decoder_t dec;   /* large: keep off the stack */
    memset(&dec, 0, sizeof(dec));
    int64_t n = 0;
    int bad = 0;

    dec.dec_in_w = take(st, "dec_in_proj.weight", (int64_t)HID_IN * 32, &n);
    dec.dec_in_b = take(st, "dec_in_proj.bias", HID_IN, &n);
    dec.conv_pre_w = take(st, "decoder.conv_pre.weight_v", (int64_t)HID_PRE * HID_IN * 7, &n);
    dec.conv_pre_wg = take(st, "decoder.conv_pre.weight_g", HID_PRE, &n);
    dec.conv_pre_b = take(st, "decoder.conv_pre.bias", HID_PRE, &n);
    if (!dec.dec_in_w || !dec.dec_in_b || !dec.conv_pre_w || !dec.conv_pre_wg || !dec.conv_pre_b) bad = 1;

    for (int s = 0; s < NSTAGE && !bad; s++) {
        char nm[160];
        fprintf(stderr, "[map] stage %d ...\n", s);
        const int in_ch = (s == 0) ? HID_PRE : (512 >> (s - 1));
        const int ch = 512 >> s;
        const int k = (s < 2) ? 9 : 4;

        snprintf(nm, sizeof nm, "decoder.ups.%d.0.weight_v", s);
        int64_t got = 0;
        float *v = take(st, nm, (int64_t)in_ch * ch * k, &got);
        snprintf(nm, sizeof nm, "decoder.ups.%d.0.weight_g", s);
        float *g = take(st, nm, in_ch, &got);
        snprintf(nm, sizeof nm, "decoder.ups.%d.0.bias", s);
        float *b = take(st, nm, ch, &got);
        if (!v || !g || !b) { bad = 1; break; }
        dec.stages[s].up_w = fold_dim0(v, g, in_ch, ch, k);   /* no wg is passed to the conv */
        dec.stages[s].up_b = b;
        dec.stages[s].rate = (s < 2) ? 5 : 2;
        dec.stages[s].kernel = k;
        dec.stages[s].channels = ch;
        free(v); free(g);
        if (!dec.stages[s].up_w) { fprintf(stderr, "fold failed stage %d\n", s); bad = 1; break; }

        for (int j = 0; j < 3 && !bad; j++) {
            h3_amp_block_t *blk = &dec.stages[s].blocks[j];
            const int rb = s * 3 + j;
            /* DAC/BigVGAN ResBlock1: the three resblocks per stage are kernel 3 / 7 / 11,
             * and inside one resblock the three conv-pair paths are dilations 1 / 3 / 5. */
            const int kk_k = (j == 0) ? 3 : (j == 1) ? 7 : 11;
            blk->channels = ch;
            for (int q = 0; q < 3; q++) { blk->kernels[q] = kk_k; blk->dilations[q] = 1 + 2 * q; }
            for (int kk = 0; kk < 3 && !bad; kk++) {
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.convs1.%d.weight_v", rb, kk);
                float *w1 = take(st, nm, (int64_t)ch * ch * kk_k, &got);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.convs1.%d.weight_g", rb, kk);
                float *g1 = take(st, nm, ch, &got);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.convs1.%d.bias", rb, kk);
                float *b1 = take(st, nm, ch, &got);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.convs2.%d.weight_v", rb, kk);
                float *w2 = take(st, nm, (int64_t)ch * ch * kk_k, &got);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.convs2.%d.weight_g", rb, kk);
                float *g2 = take(st, nm, ch, &got);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.convs2.%d.bias", rb, kk);
                float *b2 = take(st, nm, ch, &got);
                if (!w1 || !g1 || !b1 || !w2 || !g2 || !b2) { bad = 1; break; }
                blk->c1_w[kk] = w1; blk->c1_wg[kk] = g1; blk->c1_b[kk] = b1;
                blk->c2_w[kk] = w2; blk->c2_wg[kk] = g2; blk->c2_b[kk] = b2;
            }
            for (int a = 0; a < 6 && !bad; a++) {
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.activations.%d.act.alpha", rb, a);
                float *al = take(st, nm, ch, &got);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.activations.%d.act.beta", rb, a);
                float *be = take(st, nm, ch, &got);
                if (!al || !be) { bad = 1; break; }
                blk->act_alpha[a] = al; blk->act_beta[a] = be;
            }
        }
    }

    fprintf(stderr, "[map] stages done, bad=%d\n", bad);
    if (!bad) {
        dec.post_alpha = take(st, "decoder.activation_post.act.alpha", 8, &n);
        dec.post_beta  = take(st, "decoder.activation_post.act.beta", 8, &n);
        dec.post_up_filt = take(st, "decoder.activation_post.upsample.filter", 12, &n);
        dec.post_down_filt = take(st, "decoder.activation_post.downsample.lowpass.filter", 12, &n);
        dec.conv_post_w = take(st, "decoder.conv_post.weight_v", 8 * 7, &n);
        dec.conv_post_wg = take(st, "decoder.conv_post.weight_g", 1, &n);
        if (!dec.post_alpha || !dec.post_beta || !dec.post_up_filt || !dec.post_down_filt ||
            !dec.conv_post_w || !dec.conv_post_wg) bad = 1;
    }
    if (bad) { fprintf(stderr, "ABORT: weight map incomplete\n"); return 1; }
    printf("weights mapped: 7 stages x 3 blocks (21 resblocks), conv_pre %d->%d, conv_post 8->1\n",
           HID_IN, HID_PRE);
    {
        h3_amp_block_t *b0 = &dec.stages[0].blocks[0];
        const int C0 = b0->channels;
        float amn=1e30f, amx=-1e30f, bmn=1e30f, bmx=-1e30f, wmn=1e30f, wmx=-1e30f, gmn=1e30f, gmx=-1e30f;
        for (int i = 0; i < C0; i++) {
            if (b0->act_alpha[0][i] < amn) amn = b0->act_alpha[0][i];
            if (b0->act_alpha[0][i] > amx) amx = b0->act_alpha[0][i];
            if (b0->act_beta[0][i] < bmn) bmn = b0->act_beta[0][i];
            if (b0->act_beta[0][i] > bmx) bmx = b0->act_beta[0][i];
            if (b0->c1_wg[0][i] < gmn) gmn = b0->c1_wg[0][i];
            if (b0->c1_wg[0][i] > gmx) gmx = b0->c1_wg[0][i];
        }
        for (int i = 0; i < C0 * C0 * 3; i++) {
            if (b0->c1_w[0][i] < wmn) wmn = b0->c1_w[0][i];
            if (b0->c1_w[0][i] > wmx) wmx = b0->c1_w[0][i];
        }
        printf("blk0 c1_w[0][0..2]=%.6f %.6f %.6f | c2_w[0][0..2]=%.6f %.6f %.6f | same_ptr=%d\n",
               b0->c1_w[0][0], b0->c1_w[0][1], b0->c1_w[0][2],
               b0->c2_w[0][0], b0->c2_w[0][1], b0->c2_w[0][2],
               b0->c1_w[0] == b0->c2_w[0]);
        printf("blk0 ch=%d k=%d dil=%d | alpha[%.3f,%.3f] beta[%.3f,%.3f] | w_g[%.4f,%.4f] w_v[%.4f,%.4f]\n",
               C0, b0->kernels[0], b0->dilations[0], amn, amx, bmn, bmx, gmn, gmx, wmn, wmx);
    }

    /* ---- single-block mode: run one AMP block on a given [C][T] input and dump it ---- */
    if (!strcmp(argv[2], "--block")) {           /* argv: ckpt --block in.bin stage block out.bin */
        const int stage = atoi(argv[4]), blk_i = atoi(argv[5]);
        FILE *bf = fopen(argv[3], "rb");
        if (!bf) { fprintf(stderr, "cannot open %s\n", argv[3]); return 1; }
        int bh[2];
        if (fread(bh, sizeof(int), 2, bf) != 2) { fprintf(stderr, "bad header\n"); return 1; }
        const int C = bh[0], T = bh[1];
        float *xin = (float *)malloc((size_t)C * T * sizeof(float));
        float *yout = (float *)malloc((size_t)C * T * sizeof(float));
        if (fread(xin, sizeof(float), (size_t)C * T, bf) != (size_t)C * T) { fprintf(stderr, "short\n"); return 1; }
        fclose(bf);
        h3_amp_block_t *blk = &dec.stages[stage].blocks[blk_i];
        printf("block %d/%d: C=%d (header) vs blk->channels=%d, T=%d, k=%d dil=%d\n",
               stage, blk_i, C, blk->channels, T, blk->kernels[0], blk->dilations[0]);
        if (blk->channels != C) { fprintf(stderr, "channel mismatch\n"); return 1; }
        h3_amp_block_forward_public(blk, xin, yout, T);
        double ss = 0; float mn = 1e30f, mx = -1e30f;
        for (int i = 0; i < C * T; i++) { ss += (double)yout[i]*yout[i]; if (yout[i]<mn) mn=yout[i]; if (yout[i]>mx) mx=yout[i]; }
        printf("out rms %.6f range [%.3f, %.3f]\n", sqrt(ss/((double)C*T)), mn, mx);
        FILE *of2 = fopen(argv[6], "wb");
        fwrite(bh, sizeof(int), 2, of2); fwrite(yout, sizeof(float), (size_t)C*T, of2);
        fclose(of2);
        printf("wrote %s\n", argv[6]);
        return 0;
    }

    /* ---- latent fixture: [rows, cols] header, channel-major ---- */
    FILE *fp = fopen(argv[2], "rb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", argv[2]); return 1; }
    int hdr[2];
    if (fread(hdr, sizeof(int), 2, fp) != 2) { fprintf(stderr, "bad header\n"); return 1; }
    const int rows = hdr[0], cols = hdr[1];
    float *lat = (float *)malloc((size_t)rows * cols * sizeof(float));
    if (fread(lat, sizeof(float), (size_t)rows * cols, fp) != (size_t)rows * cols) {
        fprintf(stderr, "short latent\n"); return 1;
    }
    fclose(fp);
    const int nch = 2, frames = rows / nch;
    printf("latent [%d, %d] = %d ch x %d frames\n", rows, cols, nch, frames);

    /* ---- decode each channel, then interleave to [2][T_out] ---- */
    float *chans[2] = {NULL, NULL};
    int T_out = 0;
    for (int c = 0; c < nch; c++) {
        const float *zc = lat + (size_t)c * frames * cols;
        int cap = frames * 800 + 4096, nout = 0;
        float *out = (float *)malloc((size_t)cap * sizeof(float));
        if (!out) { fprintf(stderr, "oom\n"); return 1; }
        nout = h3_audio_decode(&dec, zc, out, frames);
        if (nout <= 0) { fprintf(stderr, "decode failed ch %d\n", c); return 1; }
        if (c == 0) T_out = nout; else if (nout != T_out) {
            fprintf(stderr, "channel length mismatch %d vs %d\n", nout, T_out); return 1;
        }
        chans[c] = out;
        double ss = 0; float mn = 1e9f, mx = -1e9f;
        for (int i = 0; i < nout; i++) { ss += (double)out[i]*out[i]; if (out[i]<mn) mn=out[i]; if (out[i]>mx) mx=out[i]; }
        printf("  ch %d: %d samples  rms %.4f  range [%.4f, %.4f]\n", c, nout, sqrt(ss/nout), mn, mx);
    }

    float *flat = (float *)malloc((size_t)nch * T_out * sizeof(float));
    for (int c = 0; c < nch; c++)
        memcpy(flat + (size_t)c * T_out, chans[c], (size_t)T_out * sizeof(float));

    FILE *of = fopen(argv[3], "wb");
    if (!of) { fprintf(stderr, "cannot write %s\n", argv[3]); return 1; }
    fwrite(flat, sizeof(float), (size_t)nch * T_out, of);
    fclose(of);
    printf("wrote %s  [%d, %d]%s\n", argv[3], nch, T_out,
           no_denorm ? "  (H3_AUDIO_NO_DENORM=1)" : "");
    return 0;
}
