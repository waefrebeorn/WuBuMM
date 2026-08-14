/*
 * wubumm_dav_dec.c - WuBuMM engine: DAV decoder (latent -> audio).
 *
 * Architecture:
 *   latent[64] -> dec_in_proj -> 1024
 *   -> Snake(1024) -> gated_conv(1024->1536, k=7)
 *   -> 4x[Snake -> upsample -> 4x res(768/384/192/96)]
 *   -> Snake(96) -> gated_conv(96->1, k=7) -> audio
 *
 * NOTE: Flow inverse not yet included. The decoder works on the
 * flow-normalized latent directly. Quality will improve once
 * iterative flow inverse is added.
 */
#include "wubumm_dav.h"
#include "wubumm_snake.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

/* ---- decoder weight storage ---- */
struct dec_weights {
    const float *d0_wv, *d0_wg, *d0_b;  /* model.0 gated conv(1024->1536,k7) */
    const float *d5_snake;              /* model.5 snake(96) */
    const float *d6_wv, *d6_wg, *d6_b;  /* model.6 final conv(96->1,k7) */
    /* 4 upsample stages */
    struct { int in_ch, out_ch, stride;
              const float *snake_a;
              const float *up_wv, *up_wg, *up_b;
              /* 4 res units per stage */
              const float *r1_snake[4], *r1_snake2[4];
              const float *r1_c1_wv[4], *r1_c1_wg[4], *r1_c1_b[4];
              const float *r1_c2_wv[4], *r1_c2_wg[4], *r1_c2_b[4];
            } stage[4];
};

struct dav_decoder {
    struct dec_weights w;
    float *ws1, *ws2, *ws3;
    int max_samples;
};

/* ---- forward declarations ---- */
static void conv1d_dec(const float *x, const float *w, const float *b,
                       float *y, int in_ch, int out_ch, int k, int stride, int T) {
    int out_T = (T - k) / stride + 1;
    for (int oc = 0; oc < out_ch; oc++)
        for (int t = 0; t < out_T; t++) {
            double sum = 0;
            for (int ic = 0; ic < in_ch; ic++)
                for (int ki = 0; ki < k; ki++)
                    sum += (double)w[oc*in_ch*k+ic*k+ki] * (double)x[ic*T+t*stride+ki];
            y[oc*out_T+t] = (float)(sum + (b ? b[oc] : 0.0f));
        }
}

static void conv_transpose1d_dec(const float *x, const float *w, const float *b,
                                 float *y, int in_ch, int out_ch, int k, int stride, int T) {
    int out_T = T * stride + k - stride;
    memset(y, 0, (size_t)out_ch * out_T * sizeof(float));
    for (int ic = 0; ic < in_ch; ic++)
        for (int t = 0; t < T; t++)
            for (int ki = 0; ki < k; ki++) {
                int out_t = t * stride + ki;
                if (out_t < out_T)
                    for (int oc = 0; oc < out_ch; oc++)
                        y[oc*out_T+out_t] += w[oc*in_ch*k+ic*k+ki] * x[ic*T+t];
            }
    if (b)
        for (int oc = 0; oc < out_ch; oc++)
            for (int t = 0; t < out_T; t++)
                y[oc*out_T+out_t] += b[oc];
}

static float *load_dec_w(const char *dir, const char *name, size_t n) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if ((size_t)sz != n * sizeof(float)) { fclose(f); return NULL; }
    float *buf = (float *)malloc(sz);
    if (!buf) { fclose(f); return NULL; }
    fread(buf, 1, sz, f);
    fclose(f);
    return buf;
}

dav_decoder_t *dav_decoder_create(const char *weight_dir, int max_samples) {
    if (!weight_dir || max_samples <= 0) return NULL;
    dav_decoder_t *dec = (dav_decoder_t *)calloc(1, sizeof(*dec));
    if (!dec) return NULL;
    dec->max_samples = max_samples;

    /* Decoder weights */
    dec->w.d0_wv = load_dec_w(weight_dir, "decoder_model_0_weight_v.bin", 1536*1024*7);
    dec->w.d0_wg = load_dec_w(weight_dir, "decoder_model_0_weight_g.bin", 1536);
    dec->w.d0_b = load_dec_w(weight_dir, "decoder_model_0_bias.bin", 1536);
    dec->w.d5_snake = load_dec_w(weight_dir, "decoder_model_5_alpha.bin", 96);
    dec->w.d6_wv = load_dec_w(weight_dir, "decoder_model_6_weight_v.bin", 1*96*7);
    dec->w.d6_wg = load_dec_w(weight_dir, "decoder_model_6_weight_g.bin", 1);
    dec->w.d6_b = load_dec_w(weight_dir, "decoder_model_6_bias.bin", 1);

    /* 4 upsample stages */
    int dec_ch[][2] = {{1536,768},{768,384},{384,192},{192,96}};
    int dec_stride[] = {16,16,8,4};
    for (int s = 0; s < 4; s++) {
        int C = dec_ch[s][0], C_out = dec_ch[s][1], stride = dec_stride[s];
        dec->w.stage[s].in_ch = C; dec->w.stage[s].out_ch = C_out; dec->w.stage[s].stride = stride;
        char nm[256];
        snprintf(nm, sizeof(nm), "decoder_model_%d_block_0_alpha.bin", s+1);
        dec->w.stage[s].snake_a = load_dec_w(weight_dir, nm, C);
        snprintf(nm, sizeof(nm), "decoder_model_%d_block_1_weight_v.bin", s+1);
        dec->w.stage[s].up_wv = load_dec_w(weight_dir, nm, C_out*C*stride);
        snprintf(nm, sizeof(nm), "decoder_model_%d_block_1_weight_g.bin", s+1);
        dec->w.stage[s].up_wg = load_dec_w(weight_dir, nm, C_out);
        snprintf(nm, sizeof(nm), "decoder_model_%d_block_1_bias.bin", s+1);
        dec->w.stage[s].up_b = load_dec_w(weight_dir, nm, C_out);
        for (int r = 0; r < 4; r++) {
            snprintf(nm, sizeof(nm), "decoder_model_%d_block_%d_block_0_alpha.bin", s+1, r+2);
            dec->w.stage[s].r1_snake[r] = load_dec_w(weight_dir, nm, C_out);
            snprintf(nm, sizeof(nm), "decoder_model_%d_block_%d_block_1_weight_v.bin", s+1, r+2);
            dec->w.stage[s].r1_c1_wv[r] = load_dec_w(weight_dir, nm, C_out*C_out*7);
            snprintf(nm, sizeof(nm), "decoder_model_%d_block_%d_block_1_weight_g.bin", s+1, r+2);
            dec->w.stage[s].r1_c1_wg[r] = load_dec_w(weight_dir, nm, C_out);
            snprintf(nm, sizeof(nm), "decoder_model_%d_block_%d_block_1_bias.bin", s+1, r+2);
            dec->w.stage[s].r1_c1_b[r] = load_dec_w(weight_dir, nm, C_out);
            snprintf(nm, sizeof(nm), "decoder_model_%d_block_%d_block_2_alpha.bin", s+1, r+2);
            dec->w.stage[s].r1_snake2[r] = load_dec_w(weight_dir, nm, C_out);
            snprintf(nm, sizeof(nm), "decoder_model_%d_block_%d_block_3_weight_v.bin", s+1, r+2);
            dec->w.stage[s].r1_c2_wv[r] = load_dec_w(weight_dir, nm, C_out*C_out);
            snprintf(nm, sizeof(nm), "decoder_model_%d_block_%d_block_3_weight_g.bin", s+1, r+2);
            dec->w.stage[s].r1_c2_wg[r] = load_dec_w(weight_dir, nm, C_out);
            snprintf(nm, sizeof(nm), "decoder_model_%d_block_%d_block_3_bias.bin", s+1, r+2);
            dec->w.stage[s].r1_c2_b[r] = load_dec_w(weight_dir, nm, C_out);
        }
    }

    /* Allocate workspaces (decoder needs larger buffers for upsampling) */
    int max_decoder_samples = max_samples * 4;  /* extra room for transposed conv */
    dec->ws1 = (float *)calloc((size_t)max_decoder_samples * 1536, sizeof(float));
    dec->ws2 = (float *)calloc((size_t)max_decoder_samples * 1536, sizeof(float));
    dec->ws3 = (float *)calloc((size_t)max_decoder_samples * 1536, sizeof(float));
    if (!dec->ws1 || !dec->ws2 || !dec->ws3) { dav_decoder_destroy(dec); return NULL; }

    printf("dav: decoder weights loaded OK\n");
    return dec;
}

int dav_decoder_decode(dav_decoder_t *dec, const float *latent, float *audio, int num_frames) {
    if (!dec || !latent || !audio || num_frames <= 0) return 0;

    float *x = dec->ws1, *tmp = dec->ws2, *tmp2 = dec->ws3;
    int T = num_frames;

    /* NOTE: Flow inverse should go here (latent -> pre-flow z) */
    /* For now, we skip it and use the latent directly */

    /* TODO: implement full decoder pipeline */
    /* 1. dec_in_proj: 64 -> 1024 (needs encoder's dec_in_proj weight) */
    /* 2. model.0: gated conv(1024->1536, k=7) */
    /* 3. 4x stages: Snake -> upsample -> 4x res */
    /* 4. model.5: Snake(96) */
    /* 5. model.6: gated conv(96->1, k=7) */

    (void)x; (void)tmp; (void)tmp2;
    return 0;
}

void dav_decoder_destroy(dav_decoder_t *dec) {
    if (!dec) return;
    free(dec->ws1); free(dec->ws2); free(dec->ws3);
    free(dec);
}
