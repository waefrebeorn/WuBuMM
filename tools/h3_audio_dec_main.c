/* h3_audio_dec_main.c -- decode an H3 DiT audio latent to WAV (stereo).
 *
 * Usage: h3_audio_dec_main <audio_vae.safetensors> <latent.bin> <out.wav>
 * Latent: header int32 {rows, 32}; rows = 2 channels x frames, CHANNEL-MAJOR
 * (channel 0's frames first), 32ch BigVGAN latent @ 32 kHz after decode.
 * The C decoder (src/wubumm_h3_audio_dec.c) denormalises internally.
 * Mapping follows the vendor BigVGANDecoder: rates (5,5,2,2,2,2,2),
 * kernels (9,9,4,4,4,4,4), stage = upsample + mean of 3 AMPBlocks,
 * AMPBlock = 3x (act -> conv1(dil) -> act -> conv2) residual pairs. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "wubumm_safetensors.h"
#include "wubumm_h3_audio_dec.h"

static wubumm_st_t *ST;
static float *keep[4096];
static int nkeep;
static const float *T(const char *name) {
    int64_t n = 0;
    float *p = wubumm_st_get_f32(ST, name, &n);
    if (!p) { fprintf(stderr, "FATAL: tensor %s not found\n", name); exit(1); }
    if (nkeep < 4096) keep[nkeep++] = p;
    return p;
}
static void die(const char *m) { fprintf(stderr, "FATAL: %s\n", m); exit(1); }

/* Fold weight-norm for a ConvTranspose1d weight [in][out][k]: PyTorch weight_norm(dim=0)
 * normalises per INPUT channel: w[i] = g[i] * v[i] / ||v[i]||_2 over (out,k). The C
 * decoder's stage struct has no wg slot for upsamples, so fold at load. */
static const float *fold_transpose(const char *wv_name, const char *wg_name, int64_t n_in, int64_t n_out, int64_t k) {
    const float *v = T(wv_name);
    const float *g = T(wg_name);
    float *out = malloc((size_t)n_in * n_out * k * sizeof(float));
    if (!out) die("fold alloc");
    if (nkeep < 4096) keep[nkeep++] = out;
    for (int64_t i = 0; i < n_in; i++) {
        const float *vi = v + (size_t)i * n_out * k;
        double ss = 0;
        for (int64_t j = 0; j < n_out * k; j++) ss += (double)vi[j] * vi[j];
        float scale = (float)(g[i] / sqrt(ss > 0 ? ss : 1.0));
        float *oi = out + (size_t)i * n_out * k;
        for (int64_t j = 0; j < n_out * k; j++) oi[j] = vi[j] * scale;
    }
    return out;
}

static const int RATES[7] = {5, 5, 2, 2, 2, 2, 2};
static const int UKERN[7] = {9, 9, 4, 4, 4, 4, 4};
/* Release checkpoint: ALL resunit convs are k=3 (verified shapes [C,C,3]); the (3,7,11)
 * effective spans come from dilations (1,3,5), NOT from kernel sizes. Passing k=7/11 made
 * the weight-norm reader run past the tensor allocation (gdb: conv.c:33). */
static const int RKERN[3] = {3, 7, 11};
static const int RDIL[3] = {1, 3, 5};

static void put_u32le(FILE *f, uint32_t v) { unsigned char b[4] = {v & 255, (v >> 8) & 255, (v >> 16) & 255, (v >> 24) & 255}; fwrite(b, 1, 4, f); }
static void put_u16le(FILE *f, uint32_t v) { unsigned char b[2] = {v & 255, (v >> 8) & 255}; fwrite(b, 1, 2, f); }

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s <audio_vae.safetensors> <latent.bin> <out.wav>\n", argv[0]); return 1; }
    ST = wubumm_st_open(argv[1]);
    if (!ST) die("open audio vae");

    static h3_audio_decoder_t dec;
    char nm[256];
    dec.dec_in_w = T("dec_in_proj.weight");
    dec.dec_in_b = T("dec_in_proj.bias");
    dec.conv_pre_w = T("decoder.conv_pre.weight_v");
    dec.conv_pre_wg = T("decoder.conv_pre.weight_g");
    dec.conv_pre_b = T("decoder.conv_pre.bias");
    int channels = 1024;
    for (int s = 0; s < 7; s++) {
        channels /= 2;
        dec.stages[s].channels = channels;
        dec.stages[s].rate = RATES[s];
        dec.stages[s].kernel = UKERN[s];
        int cin = (s == 0) ? 1024 : dec.stages[s - 1].channels;
        snprintf(nm, sizeof nm, "decoder.ups.%d.0.weight_v", s);
        char nmg[256]; snprintf(nmg, sizeof nmg, "decoder.ups.%d.0.weight_g", s);
        dec.stages[s].up_w = fold_transpose(nm, nmg, cin, channels, UKERN[s]);
        snprintf(nm, sizeof nm, "decoder.ups.%d.0.bias", s); dec.stages[s].up_b = T(nm);
        for (int j = 0; j < 3; j++) {
            int rb = s * 3 + j;
            h3_amp_block_t *b = &dec.stages[s].blocks[j];
            b->channels = channels;
            for (int u = 0; u < 3; u++) {
                /* Vendor AMPBlock1(channels, kernel_size): ONE kernel size per BLOCK
                 * (3/7/11 by block index j), dilations (1,3,5) across the 3 sub-convs.
                 * The old code indexed RKERN by sub-conv u instead of block j, so every
                 * block used kernels {3,7,11} -- only block0/sub0 (k=3,dil=1) happened
                 * to match the oracle; everything downstream was garbage-conv. */
                b->kernels[u] = RKERN[j];
                b->dilations[u] = RDIL[u];
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.convs1.%d.weight_v", rb, u); b->c1_w[u] = T(nm);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.convs1.%d.weight_g", rb, u); b->c1_wg[u] = T(nm);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.convs1.%d.bias", rb, u); b->c1_b[u] = T(nm);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.convs2.%d.weight_v", rb, u); b->c2_w[u] = T(nm);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.convs2.%d.weight_g", rb, u); b->c2_wg[u] = T(nm);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.convs2.%d.bias", rb, u); b->c2_b[u] = T(nm);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.activations.%d.act.alpha", rb, 2 * u); b->act_alpha[2 * u] = T(nm);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.activations.%d.act.beta", rb, 2 * u); b->act_beta[2 * u] = T(nm);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.activations.%d.upsample.filter", rb, 2 * u); b->up_filt[2 * u] = T(nm);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.activations.%d.downsample.lowpass.filter", rb, 2 * u); b->down_filt[2 * u] = T(nm);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.activations.%d.act.alpha", rb, 2 * u + 1); b->act_alpha[2 * u + 1] = T(nm);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.activations.%d.act.beta", rb, 2 * u + 1); b->act_beta[2 * u + 1] = T(nm);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.activations.%d.upsample.filter", rb, 2 * u + 1); b->up_filt[2 * u + 1] = T(nm);
                snprintf(nm, sizeof nm, "decoder.resblocks.%d.activations.%d.downsample.lowpass.filter", rb, 2 * u + 1); b->down_filt[2 * u + 1] = T(nm);
            }
        }
    }
    dec.post_alpha = T("decoder.activation_post.act.alpha");
    dec.post_beta = T("decoder.activation_post.act.beta");
    dec.post_up_filt = T("decoder.activation_post.upsample.filter");
    dec.post_down_filt = T("decoder.activation_post.downsample.lowpass.filter");
    dec.conv_post_w = T("decoder.conv_post.weight_v");
    dec.conv_post_wg = T("decoder.conv_post.weight_g");
    fprintf(stderr, "[audio] weights loaded (%d tensors kept)\n", nkeep);

    FILE *fi = fopen(argv[2], "rb");
    if (!fi) die("open latent");
    int dims[2] = {0, 0};
    if (fread(dims, 4, 2, fi) != 2) die("latent header");
    int rows = dims[0], C = dims[1];
    if (C != 32 || rows <= 0 || (rows % 2) != 0) die("latent shape not <even rows>x32");
    int frames = rows / 2;
    float *lat = malloc((size_t)rows * 32 * 4);
    if (fread(lat, 4, (size_t)rows * 32, fi) != (size_t)rows * 32) die("latent read");
    fclose(fi);

    int hop = 1;
    for (int s = 0; s < 7; s++) hop *= RATES[s];
    int nsamp = frames * hop;
    float *ch[2];
    for (int c = 0; c < 2; c++) {
        ch[c] = malloc((size_t)nsamp * 4);
        if (!h3_audio_decode(&dec, lat + (size_t)c * frames * 32, ch[c], frames))
            die("h3_audio_decode failed");
        double ss = 0;
        for (int i = 0; i < nsamp; i++) { double v = ch[c][i]; ss += v * v; }
        fprintf(stderr, "[audio] ch%d: %d samples (%.3fs @32k) rms %.5f\n", c, nsamp, nsamp / 32000.0, sqrt(ss / nsamp));
    }

    float peak = 0.f;
    for (int c = 0; c < 2; c++)
        for (int i = 0; i < nsamp; i++) { float a = fabsf(ch[c][i]); if (a > peak) peak = a; }
    float wscale = (peak > 0.98f && peak > 0.f) ? 0.98f / peak : 1.f;
    fprintf(stderr, "[audio] peak %.4f, wav scale %.4f\n", peak, wscale);
    FILE *fo = fopen(argv[3], "wb");
    if (!fo) die("open wav out");
    uint32_t data_bytes = (uint32_t)nsamp * 2 * 2;
    fwrite("RIFF", 1, 4, fo); put_u32le(fo, 36 + data_bytes); fwrite("WAVE", 1, 4, fo);
    fwrite("fmt ", 1, 4, fo); put_u32le(fo, 16); put_u16le(fo, 1); put_u16le(fo, 2);
    put_u32le(fo, 32000); put_u32le(fo, 32000 * 2 * 2); put_u16le(fo, 4); put_u16le(fo, 16);
    fwrite("data", 1, 4, fo); put_u32le(fo, data_bytes);
    for (int i = 0; i < nsamp; i++) {
        for (int c = 0; c < 2; c++) {
            float v = ch[c][i] * wscale;
            if (v > 1.f) v = 1.f; else if (v < -1.f) v = -1.f;
            int16_t s16 = (int16_t)(v * 32767.f);
            fwrite(&s16, 2, 1, fo);
        }
    }
    fclose(fo);
    fprintf(stderr, "[audio] wrote %s (%d frames/ch, %d samples)\n", argv[3], frames, nsamp);
    return 0;
}
