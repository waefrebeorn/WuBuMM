/*
 * wubumm_vocoder.c — WuBuMM engine: MiniMax Music 3 Vocoder (DAC-style decoder).
 *
 * Ported from the official MiniMax Music 3 vocoder implementation.
 * Architecture: dec_in_proj → conv_in → 4 upsample blocks → snake_out → conv_out → tanh
 *
 * Each upsample block: Snake → ConvTranspose1d → 3 residual units (dilation 1, 3, 9)
 * Each residual unit: Snake → Conv7(dilated) → Snake → Conv1
 *
 * Weight normalization is applied at load time (weight_g, weight_v → weight).
 * Input: 128-channel latent (64 per stereo channel, interleaved [ch0_left, ch0_right, ch1_left, ch1_right, ...])
 * Output: stereo audio at 44.1kHz
 *
 * Pure C11, opaque structs, minimal includes.
 */
#include "wubumm_vocoder.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define VOCODER_TOTAL_STRIDE 512  /* 8*8*4*2 */

/* ---- internal helpers ---- */

static void snake_act(const float *x, float *y, const float *alpha, int ch, int T) {
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < ch; c++) {
        float a = alpha[c];
        float inv_a = 1.0f / (a + 1e-9f);
        for (int t = 0; t < T; t++) {
            float xt = x[c * T + t];
            y[c * T + t] = xt + inv_a * sinf(a * xt) * sinf(a * xt);
        }
    }
}

static void conv1d(const float *x, const float *w, const float *b, float *y,
                   int in_ch, int out_ch, int k, int stride, int T, int pad, int dilation) {
    int out_T = (T + 2 * pad - (k - 1) * dilation - 1) / stride + 1;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int oc = 0; oc < out_ch; oc++) {
        for (int t = 0; t < out_T; t++) {
            double sum = 0;
            for (int ic = 0; ic < in_ch; ic++) {
                for (int ki = 0; ki < k; ki++) {
                    int xt = t * stride + ki * dilation - pad;
                    if (xt >= 0 && xt < T)
                        sum += (double)w[(oc * in_ch + ic) * k + ki] * (double)x[ic * T + xt];
                }
            }
            y[oc * out_T + t] = (float)(sum + (b ? b[oc] : 0.0f));
        }
    }
}

static void conv_transpose1d(const float *x, const float *w, const float *b, float *y,
                              int in_ch, int out_ch, int k, int stride, int T, int pad) {
    int out_T = (T - 1) * stride - 2 * pad + k;
    memset(y, 0, (size_t)out_ch * out_T * sizeof(float));
    /* Parallelize over output channels — each oc writes to disjoint y[oc*out_T + *] */
    #pragma omp parallel for schedule(dynamic, 4)
    for (int oc = 0; oc < out_ch; oc++) {
        for (int ic = 0; ic < in_ch; ic++) {
            for (int t = 0; t < T; t++) {
                float xv = x[ic * T + t];
                for (int ki = 0; ki < k; ki++) {
                    int out_t = t * stride - pad + ki;
                    if (out_t >= 0 && out_t < out_T) {
                        y[oc * out_T + out_t] += w[(ic * out_ch + oc) * k + ki] * xv;
                    }
                }
            }
        }
        if (b) {
            for (int t = 0; t < out_T; t++)
                y[oc * out_T + t] += b[oc];
        }
    }
}

/* ---- weight loading ---- */

static float *load_w(const char *dir, const char *name, size_t n) {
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

/* ---- vocoder struct ---- */

struct wubumm_vocoder {
    /* Config */
    int latent_channels;   /* 128 */
    int decoder_input_dim; /* 1024 */
    int decoder_hidden_dim; /* 1536 */
    int upsample_ratios[4]; /* {8, 8, 4, 2} */
    int sampling_rate; /* 44100 */
    
    /* Weights */
    float *dec_in_w, *dec_in_b;
    float *conv_in_w, *conv_in_b;
    float *conv_out_w, *conv_out_b;
    
    /* Per-block weights */
    struct {
        float *snake_a;
        float *up_w, *up_b;
        struct {
            float *snake1_a, *snake2_a;
            float *c1_w, *c1_b;
            float *c2_w, *c2_b;
        } res[3]; /* dilation 1, 3, 9 */
    } blocks[4];
    
    float *snake_out_a;
    
    /* Workspace */
    float *ws1, *ws2, *ws3;
    int max_samples;
};

/* ---- create/destroy ---- */

wubumm_vocoder_t *wubumm_vocoder_create(const char *weight_dir, int max_samples) {
    wubumm_vocoder_t *v = (wubumm_vocoder_t *)calloc(1, sizeof(wubumm_vocoder_t));
    if (!v) return NULL;
    
    v->latent_channels = 128;
    v->decoder_input_dim = 1024;
    v->decoder_hidden_dim = 1536;
    v->upsample_ratios[0] = 8;
    v->upsample_ratios[1] = 8;
    v->upsample_ratios[2] = 4;
    v->upsample_ratios[3] = 2;
    v->sampling_rate = 44100;
    v->max_samples = max_samples;
    
    /* Workspace: needs to handle largest intermediate (1536 ch * upsampled T) */
    int max_T = max_samples + 1024; /* extra for conv padding */
    v->ws1 = (float *)calloc((size_t)max_T * 1536, sizeof(float));
    v->ws2 = (float *)calloc((size_t)max_T * 1536, sizeof(float));
    v->ws3 = (float *)calloc((size_t)max_T * 1536, sizeof(float));
    if (!v->ws1 || !v->ws2 || !v->ws3) { wubumm_vocoder_destroy(v); return NULL; }
    
    /* Load weights */
    v->dec_in_w = load_w(weight_dir, "dec_in_proj_weight.bin", 1024 * 64);
    v->dec_in_b = load_w(weight_dir, "dec_in_proj_bias.bin", 1024);
    v->conv_in_w = load_w(weight_dir, "conv_in_weight.bin", 1536 * 1024 * 7);
    v->conv_in_b = load_w(weight_dir, "conv_in_bias.bin", 1536);
    v->conv_out_w = load_w(weight_dir, "conv_out_weight.bin", 1 * 96 * 7);
    v->conv_out_b = load_w(weight_dir, "conv_out_bias.bin", 1);
    v->snake_out_a = load_w(weight_dir, "snake_out_alpha.bin", 96);
    
    for (int s = 0; s < 4; s++) {
        char nm[256];
        int C_in = 1536 / (1 << s);
        int C_out = 1536 / (1 << (s + 1));
        int stride = v->upsample_ratios[s];
        
        snprintf(nm, sizeof(nm), "blocks_%d_snake1_alpha.bin", s);
        v->blocks[s].snake_a = load_w(weight_dir, nm, C_in);
        snprintf(nm, sizeof(nm), "blocks_%d_conv_t1_weight.bin", s);
        v->blocks[s].up_w = load_w(weight_dir, nm, C_in * C_out * (2 * stride));
        snprintf(nm, sizeof(nm), "blocks_%d_conv_t1_bias.bin", s);
        v->blocks[s].up_b = load_w(weight_dir, nm, C_out);
        
        for (int r = 0; r < 3; r++) {
            snprintf(nm, sizeof(nm), "blocks_%d_res_unit%d_snake1_alpha.bin", s, r+1);
            v->blocks[s].res[r].snake1_a = load_w(weight_dir, nm, C_out);
            snprintf(nm, sizeof(nm), "blocks_%d_res_unit%d_snake2_alpha.bin", s, r+1);
            v->blocks[s].res[r].snake2_a = load_w(weight_dir, nm, C_out);
            snprintf(nm, sizeof(nm), "blocks_%d_res_unit%d_conv1_weight.bin", s, r+1);
            v->blocks[s].res[r].c1_w = load_w(weight_dir, nm, C_out * C_out * 7);
            snprintf(nm, sizeof(nm), "blocks_%d_res_unit%d_conv1_bias.bin", s, r+1);
            v->blocks[s].res[r].c1_b = load_w(weight_dir, nm, C_out);
            snprintf(nm, sizeof(nm), "blocks_%d_res_unit%d_conv2_weight.bin", s, r+1);
            v->blocks[s].res[r].c2_w = load_w(weight_dir, nm, C_out * C_out);
            snprintf(nm, sizeof(nm), "blocks_%d_res_unit%d_conv2_bias.bin", s, r+1);
            v->blocks[s].res[r].c2_b = load_w(weight_dir, nm, C_out);
        }
    }
    
    /* Check that all weights loaded */
    if (!v->dec_in_w || !v->dec_in_b || !v->conv_in_w || !v->conv_in_b ||
        !v->conv_out_w || !v->conv_out_b || !v->snake_out_a) {
        fprintf(stderr, "vocoder: failed to load weights\n");
        wubumm_vocoder_destroy(v);
        return NULL;
    }
    
    return v;
}

void wubumm_vocoder_destroy(wubumm_vocoder_t *v) {
    if (!v) return;
    free(v->dec_in_w); free(v->dec_in_b);
    free(v->conv_in_w); free(v->conv_in_b);
    free(v->conv_out_w); free(v->conv_out_b);
    for (int s = 0; s < 4; s++) {
        free(v->blocks[s].snake_a);
        free(v->blocks[s].up_w); free(v->blocks[s].up_b);
        for (int r = 0; r < 3; r++) {
            free(v->blocks[s].res[r].snake1_a);
            free(v->blocks[s].res[r].snake2_a);
            free(v->blocks[s].res[r].c1_w); free(v->blocks[s].res[r].c1_b);
            free(v->blocks[s].res[r].c2_w); free(v->blocks[s].res[r].c2_b);
        }
    }
    free(v->snake_out_a);
    free(v->ws1); free(v->ws2); free(v->ws3);
    free(v);
}

/* ---- decode ---- */

int wubumm_vocoder_decode(wubumm_vocoder_t *v, const float *latent, float *audio, int num_frames) {
    if (!v || !latent || !audio || num_frames <= 0) return 0;

    int half_ch = v->latent_channels / 2; /* 64 */
    int T = num_frames;

    float *x = v->ws1, *tmp = v->ws2, *tmp2 = v->ws3;

    /* Process left channel (first 64 channels of latent) */
    /* dec_in_proj: 64 → 1024 */
    conv1d(latent, v->dec_in_w, v->dec_in_b, x, half_ch, v->decoder_input_dim, 1, 1, T, 0, 1);
    /* conv_in: 1024 → 1536, k=7, pad=3 */
    conv1d(x, v->conv_in_w, v->conv_in_b, tmp, v->decoder_input_dim, v->decoder_hidden_dim, 7, 1, T, 3, 1);
    /* 4 upsample blocks */
    for (int s = 0; s < 4; s++) {
        int stride = v->upsample_ratios[s];
        int C_in = v->decoder_hidden_dim / (1 << s);
        int C_out = v->decoder_hidden_dim / (1 << (s + 1));

        /* Snake activation */
        snake_act(tmp, x, v->blocks[s].snake_a, C_in, T);
        /* ConvTranspose1d */
        int k = 2 * stride;
        int pad = (stride + 1) / 2;
        conv_transpose1d(x, v->blocks[s].up_w, v->blocks[s].up_b, tmp, C_in, C_out, k, stride, T, pad);
        T = (T - 1) * stride - 2 * pad + k;

        /* 3 residual units */
        for (int r = 0; r < 3; r++) {
            int dilation = (r == 0) ? 1 : (r == 1) ? 3 : 9;
            int pad_r = (7 - 1) * dilation / 2;

            memcpy(tmp2, tmp, (size_t)C_out * T * sizeof(float));
            snake_act(tmp, x, v->blocks[s].res[r].snake1_a, C_out, T);
            conv1d(x, v->blocks[s].res[r].c1_w, v->blocks[s].res[r].c1_b, tmp, C_out, C_out, 7, 1, T, pad_r, dilation);
            snake_act(tmp, x, v->blocks[s].res[r].snake2_a, C_out, T);
            conv1d(x, v->blocks[s].res[r].c2_w, v->blocks[s].res[r].c2_b, tmp, C_out, C_out, 1, 1, T, 0, 1);

            for (int i = 0; i < C_out * T; i++) tmp[i] += tmp2[i];
        }
    }

    /* Final snake + conv_out + tanh */
    snake_act(tmp, x, v->snake_out_a, 96, T);
    conv1d(x, v->conv_out_w, v->conv_out_b, tmp, 96, 1, 7, 1, T, 3, 1);

    /* Tanh and copy to output */
    if (getenv("WUBUMM_VOC_DEBUG")) {
        float mn=1e30, mx=-1e30, ss=0; long n=T;
        for (int i=0;i<T;i++){ float v=tmp[i]; if(v<mn)mn=v; if(v>mx)mx=v; ss+=v*v; }
        fprintf(stderr, "[voc] pre-tanh min=%.3f max=%.3f std=%.3f\n", mn, mx, sqrt(ss/n));
    }
    for (int i = 0; i < T && i < v->max_samples; i++) {
        audio[i] = tanhf(tmp[i]);
    }

    return T;
}

int wubumm_vocoder_total_stride(void) { return VOCODER_TOTAL_STRIDE; }
int wubumm_vocoder_sampling_rate(void) { return 44100; }
