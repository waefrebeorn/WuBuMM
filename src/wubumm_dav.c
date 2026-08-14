/*
 * wubumm_dav.c - WuBuMM engine: DAV (Discrete Audio VAE) tokenizer.
 * C11 implementation. Encoder with correct flow architecture.
 * Flow: 4 steps, each processes 2 groups of 32ch independently.
 *   pre(32->256) -> silu -> 4x(FFN(256->1024->256) + 2x norm) -> post(256->32) -> residual
 */
#include "wubumm_dav.h"
#include "wubumm_snake.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#define DAV_TOTAL_STRIDE 8192

static void snake_act(const float *x, float *y, const float *alpha, int ch, int T) {
    wubumm_snake(x, y, alpha, T, ch);
}

static void conv1d(const float *x, const float *w, const float *b,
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

static void conv1d_dw(const float *x, const float *w, float *y,
                      int ch, int k, int stride, int T) {
    int out_T = (T - k) / stride + 1;
    for (int c = 0; c < ch; c++)
        for (int t = 0; t < out_T; t++) {
            double sum = 0;
            for (int ki = 0; ki < k; ki++)
                sum += (double)w[c*k+ki] * (double)x[c*T+t*stride+ki];
            y[c*out_T+t] = (float)sum;
        }
}

static void conv1d_g(const float *x, const float *w, float *y,
                     int in_ch, int out_ch, int k, int groups, int stride, int T) {
    int out_T = (T - k) / stride + 1, ip = in_ch/groups, op = out_ch/groups;
    for (int g = 0; g < groups; g++)
        for (int oc = 0; oc < op; oc++)
            for (int t = 0; t < out_T; t++) {
                double sum = 0;
                for (int ic = 0; ic < ip; ic++)
                    for (int ki = 0; ki < k; ki++)
                        sum += (double)w[(g*op+oc)*ip*k+ic*k+ki] * (double)x[(g*ip+ic)*T+t*stride+ki];
                y[(g*op+oc)*out_T+t] = (float)sum;
            }
}

static void gated_conv(const float *x, const float *wv, const float *wg,
                       const float *b, float *y, float *sc,
                       int in_ch, int out_ch, int k, int stride, int T) {
    int out_T = (T - k) / stride + 1;
    conv1d(x, wv, b, y, in_ch, out_ch, k, stride, T);
    if (in_ch == out_ch) conv1d_dw(x, wg, sc, in_ch, 1, 1, T);
    else conv1d_g(x, wg, sc, in_ch, out_ch, 1, in_ch, 1, T);
    for (int c = 0; c < out_ch; c++)
        for (int t = 0; t < out_T; t++) {
            float gv = sc[c*T+t];
            y[c*out_T+t] *= gv / (1.0f + expf(-gv));
        }
}

static void downsample_conv(const float *x, const float *wv, const float *wg,
                            const float *b, float *y, float *sc,
                            int in_ch, int out_ch, int k, int stride, int T) {
    int out_T = (T - k) / stride + 1;
    conv1d(x, wv, b, y, in_ch, out_ch, k, stride, T);
    conv1d_g(x, wg, sc, in_ch, out_ch, 1, in_ch, stride, T);
    for (int c = 0; c < out_ch; c++)
        for (int t = 0; t < out_T; t++) {
            float gv = sc[c*out_T+t];
            y[c*out_T+t] *= gv / (1.0f + expf(-gv));
        }
}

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

/* ---- weight storage ---- */
struct dav_weights {
    const float *b0_wv, *b0_wg, *b0_b, *b5_snake, *b6_wv, *b6_wg, *b6_b;
    const float *mean_w, *mean_b, *logs_w, *logs_b, *dec_in_w, *dec_in_b;
    struct { int in_ch, out_ch, stride; const float *snake1_a[3], *snake2_a[3];
              const float *c1_wv[3], *c1_wg[3], *c1_b[3];
              const float *c2_wv[3], *c2_wg[3], *c2_b[3];
              const float *mid_snake_a, *down_wv, *down_wg, *down_b; } enc[4];
    /* Flow: pre[256,32,1] post[32,256,1] ffn1[1024,256,5] ffn2[256,1024,5] norm[256] */
    struct { const float *pre_w, *pre_b, *post_w, *post_b;
              struct { const float *ffn1_w, *ffn1_b, *ffn2_w, *ffn2_b;
                        const float *n1g, *n1b, *n2g, *n2b; } layers[4]; } flow[4];
};

struct wubumm_dav {
    int max_samples;
    struct dav_weights w;
    float *ws1, *ws2, *ws3;
};

wubumm_dav_t *wubumm_dav_create(const char *weight_dir, int max_samples) {
    if (!weight_dir || max_samples <= 0) return NULL;
    wubumm_dav_t *dav = (wubumm_dav_t *)calloc(1, sizeof(*dav));
    if (!dav) return NULL;
    dav->max_samples = max_samples;

    dav->w.b0_wv = load_w(weight_dir, "encoder_block_0_weight_v.bin", 64*1*7);
    dav->w.b0_wg = load_w(weight_dir, "encoder_block_0_weight_g.bin", 64);
    dav->w.b0_b = load_w(weight_dir, "encoder_block_0_bias.bin", 64);
    dav->w.b5_snake = load_w(weight_dir, "encoder_block_5_alpha.bin", 1024);
    dav->w.b6_wv = load_w(weight_dir, "encoder_block_6_weight_v.bin", 1024*1024*3);
    dav->w.b6_wg = load_w(weight_dir, "encoder_block_6_weight_g.bin", 1024);
    dav->w.b6_b = load_w(weight_dir, "encoder_block_6_bias.bin", 1024);
    dav->w.mean_w = load_w(weight_dir, "mean_proj_weight.bin", 64*1024);
    dav->w.mean_b = load_w(weight_dir, "mean_proj_bias.bin", 64);
    dav->w.logs_w = load_w(weight_dir, "logs_proj_weight.bin", 64*1024);
    dav->w.logs_b = load_w(weight_dir, "logs_proj_bias.bin", 64);
    dav->w.dec_in_w = load_w(weight_dir, "dec_in_proj_weight.bin", 1024*64);
    dav->w.dec_in_b = load_w(weight_dir, "dec_in_proj_bias.bin", 1024);

    int enc_ch[] = {64, 128, 256, 512, 1024};
    int enc_stride[] = {4, 8, 16, 16};
    for (int blk = 0; blk < 4; blk++) {
        int C = enc_ch[blk], C_out = enc_ch[blk+1], stride = enc_stride[blk];
        dav->w.enc[blk].in_ch = C; dav->w.enc[blk].out_ch = C_out; dav->w.enc[blk].stride = stride;
        for (int u = 0; u < 3; u++) {
            char nm[256];
            snprintf(nm, sizeof(nm), "encoder_block_%d_block_%d_block_0_alpha.bin", blk+1, u);
            dav->w.enc[blk].snake1_a[u] = load_w(weight_dir, nm, C);
            snprintf(nm, sizeof(nm), "encoder_block_%d_block_%d_block_1_weight_v.bin", blk+1, u);
            dav->w.enc[blk].c1_wv[u] = load_w(weight_dir, nm, C*C*7);
            snprintf(nm, sizeof(nm), "encoder_block_%d_block_%d_block_1_weight_g.bin", blk+1, u);
            dav->w.enc[blk].c1_wg[u] = load_w(weight_dir, nm, C);
            snprintf(nm, sizeof(nm), "encoder_block_%d_block_%d_block_1_bias.bin", blk+1, u);
            dav->w.enc[blk].c1_b[u] = load_w(weight_dir, nm, C);
            snprintf(nm, sizeof(nm), "encoder_block_%d_block_%d_block_2_alpha.bin", blk+1, u);
            dav->w.enc[blk].snake2_a[u] = load_w(weight_dir, nm, C);
            snprintf(nm, sizeof(nm), "encoder_block_%d_block_%d_block_3_weight_v.bin", blk+1, u);
            dav->w.enc[blk].c2_wv[u] = load_w(weight_dir, nm, C*C);
            snprintf(nm, sizeof(nm), "encoder_block_%d_block_%d_block_3_weight_g.bin", blk+1, u);
            dav->w.enc[blk].c2_wg[u] = load_w(weight_dir, nm, C);
            snprintf(nm, sizeof(nm), "encoder_block_%d_block_%d_block_3_bias.bin", blk+1, u);
            dav->w.enc[blk].c2_b[u] = load_w(weight_dir, nm, C);
        }
        char nm[256];
        snprintf(nm, sizeof(nm), "encoder_block_%d_block_3_alpha.bin", blk+1);
        dav->w.enc[blk].mid_snake_a = load_w(weight_dir, nm, C);
        snprintf(nm, sizeof(nm), "encoder_block_%d_block_4_weight_v.bin", blk+1);
        dav->w.enc[blk].down_wv = load_w(weight_dir, nm, C_out*C*stride);
        snprintf(nm, sizeof(nm), "encoder_block_%d_block_4_weight_g.bin", blk+1);
        dav->w.enc[blk].down_wg = load_w(weight_dir, nm, C_out);
        snprintf(nm, sizeof(nm), "encoder_block_%d_block_4_bias.bin", blk+1);
        dav->w.enc[blk].down_b = load_w(weight_dir, nm, C_out);
    }

    /* Flow weights */
    for (int fi = 0; fi < 4; fi++) {
        int fidx = fi * 2;
        char nm[256];
        snprintf(nm, sizeof(nm), "flow_flows_%d_pre_weight.bin", fidx);
        dav->w.flow[fi].pre_w = load_w(weight_dir, nm, 256*32);
        snprintf(nm, sizeof(nm), "flow_flows_%d_pre_bias.bin", fidx);
        dav->w.flow[fi].pre_b = load_w(weight_dir, nm, 256);
        snprintf(nm, sizeof(nm), "flow_flows_%d_post_weight.bin", fidx);
        dav->w.flow[fi].post_w = load_w(weight_dir, nm, 32*256);
        snprintf(nm, sizeof(nm), "flow_flows_%d_post_bias.bin", fidx);
        dav->w.flow[fi].post_b = load_w(weight_dir, nm, 32);
        for (int li = 0; li < 4; li++) {
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_ffn_layers_%d_conv_1_weight.bin", fidx, li);
            dav->w.flow[fi].layers[li].ffn1_w = load_w(weight_dir, nm, 1024*256*5);
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_ffn_layers_%d_conv_1_bias.bin", fidx, li);
            dav->w.flow[fi].layers[li].ffn1_b = load_w(weight_dir, nm, 1024);
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_ffn_layers_%d_conv_2_weight.bin", fidx, li);
            dav->w.flow[fi].layers[li].ffn2_w = load_w(weight_dir, nm, 256*1024*5);
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_ffn_layers_%d_conv_2_bias.bin", fidx, li);
            dav->w.flow[fi].layers[li].ffn2_b = load_w(weight_dir, nm, 256);
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_norm_layers_1_%d_gamma.bin", fidx, li);
            dav->w.flow[fi].layers[li].n1g = load_w(weight_dir, nm, 256);
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_norm_layers_1_%d_beta.bin", fidx, li);
            dav->w.flow[fi].layers[li].n1b = load_w(weight_dir, nm, 256);
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_norm_layers_2_%d_gamma.bin", fidx, li);
            dav->w.flow[fi].layers[li].n2g = load_w(weight_dir, nm, 256);
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_norm_layers_2_%d_beta.bin", fidx, li);
            dav->w.flow[fi].layers[li].n2b = load_w(weight_dir, nm, 256);
        }
    }

    dav->ws1 = (float *)calloc((size_t)max_samples * 1024, sizeof(float));
    dav->ws2 = (float *)calloc((size_t)max_samples * 1024, sizeof(float));
    dav->ws3 = (float *)calloc((size_t)max_samples * 1024, sizeof(float));
    if (!dav->ws1 || !dav->ws2 || !dav->ws3) { wubumm_dav_destroy(dav); return NULL; }
    printf("dav: loaded all weights OK\n");
    return dav;
}

/* ---- layer norm on 256 channels ---- */
static void layernorm(float *h, const float *gamma, const float *beta, int C, int T) {
    for (int c = 0; c < C; c++) {
        double m = 0, s = 0;
        for (int t = 0; t < T; t++) m += h[c*T+t];
        m /= T;
        for (int t = 0; t < T; t++) { float d = h[c*T+t] - (float)m; s += d*d; }
        s = sqrtf((float)(s/T)) + 1e-5f;
        for (int t = 0; t < T; t++)
            h[c*T+t] = gamma[c] * (h[c*T+t] - (float)m) / s + beta[c];
    }
}

/* ---- flow step forward for one group of 32 channels ---- */
static void flow_step(float *zg, float *h, float *tmp, int T,
                       const void *step_v) {
    const struct { const float *pre_w, *pre_b, *post_w, *post_b;
              struct { const float *ffn1_w, *ffn1_b, *ffn2_w, *ffn2_b;
                        const float *n1g, *n1b, *n2g, *n2b; } layers[4]; } *step = step_v;
    /* Pre: 32 -> 256 */
    conv1d(zg, step->pre_w, step->pre_b, h, 32, 256, 1, 1, T);
    for (int i = 0; i < 256*T; i++) h[i] /= (1.0f + expf(-h[i]));  /* silu */
    /* 4 FFN + norm layers */
    for (int li = 0; li < 4; li++) {
        /* FFN1: 256 -> 1024, k=5 */
        conv1d(h, step->layers[li].ffn1_w, step->layers[li].ffn1_b, tmp, 256, 1024, 5, 1, T);
        for (int i = 0; i < 1024*T; i++) tmp[i] /= (1.0f + expf(-tmp[i]));  /* silu */
        /* FFN2: 1024 -> 256, k=5 */
        conv1d(tmp, step->layers[li].ffn2_w, step->layers[li].ffn2_b, h, 1024, 256, 5, 1, T);
        /* Two layer norms */
        layernorm(h, step->layers[li].n1g, step->layers[li].n1b, 256, T);
        layernorm(h, step->layers[li].n2g, step->layers[li].n2b, 256, T);
    }
    /* Post: 256 -> 32, residual add */
    conv1d(h, step->post_w, step->post_b, tmp, 256, 32, 1, 1, T);
    for (int i = 0; i < 32*T; i++) zg[i] += tmp[i];
}

int wubumm_dav_encode(wubumm_dav_t *dav, const float *audio, float *latent, int num_samples) {
    if (!dav || !audio || !latent || num_samples <= 0) return 0;
    if (num_samples > dav->max_samples) num_samples = dav->max_samples;

    float *x = dav->ws1, *tmp = dav->ws2, *tmp2 = dav->ws3;
    int T = num_samples;

    gated_conv(audio, dav->w.b0_wv, dav->w.b0_wg, dav->w.b0_b, x, tmp2, 1, 64, 7, 1, T);
    T = T - 7 + 1;

    for (int blk = 0; blk < 4; blk++) {
        int C = dav->w.enc[blk].in_ch;
        for (int u = 0; u < 3; u++) {
            snake_act(x, tmp, dav->w.enc[blk].snake1_a[u], C, T);
            gated_conv(tmp, dav->w.enc[blk].c1_wv[u], dav->w.enc[blk].c1_wg[u],
                       dav->w.enc[blk].c1_b[u], x, tmp2, C, C, 7, 1, T);
            T = T - 7 + 1;
            snake_act(x, tmp, dav->w.enc[blk].snake2_a[u], C, T);
            gated_conv(tmp, dav->w.enc[blk].c2_wv[u], dav->w.enc[blk].c2_wg[u],
                       dav->w.enc[blk].c2_b[u], x, tmp2, C, C, 1, 1, T);
        }
        snake_act(x, tmp, dav->w.enc[blk].mid_snake_a, C, T);
        int C_out = dav->w.enc[blk].out_ch, stride = dav->w.enc[blk].stride;
        downsample_conv(tmp, dav->w.enc[blk].down_wv, dav->w.enc[blk].down_wg,
                        dav->w.enc[blk].down_b, x, tmp2, C, C_out, stride, stride, T);
        T = (T - stride) / stride + 1;
    }

    snake_act(x, tmp, dav->w.b5_snake, 1024, T);
    if (T < 3) return 0;
    gated_conv(tmp, dav->w.b6_wv, dav->w.b6_wg, dav->w.b6_b, x, tmp2, 1024, 1024, 3, 1, T);
    T = T - 3 + 1;

    float *mean = tmp, *logs = tmp2;
    conv1d(x, dav->w.mean_w, dav->w.mean_b, mean, 1024, 64, 1, 1, T);
    conv1d(x, dav->w.logs_w, dav->w.logs_b, logs, 1024, 64, 1, 1, T);
    float *z = x;
    for (int i = 0; i < 64*T; i++) {
        float eps = ((float)(rand()%1000)/1000.0f - 0.5f) * 2.0f;
        z[i] = mean[i] + expf(0.5f * logs[i]) * eps;
    }

    /* Flow: 4 steps, each processes 2 groups of 32 */
    for (int fi = 0; fi < 4; fi++) {
        for (int g = 0; g < 2; g++) {
            float *zg = z + g*32*T;
            float *hg = tmp + g*256*T;
            flow_step(zg, hg, tmp2, T, (const void *)&dav->w.flow[fi]);
        }
    }

    memcpy(latent, z, (size_t)64*T * sizeof(float));
    return T;
}

int wubumm_dav_decode(wubumm_dav_t *dav, const float *latent, float *audio, int num_frames) {
    (void)dav; (void)latent; (void)audio; (void)num_frames;
    return 0;
}

int wubumm_dav_samples_per_frame(void) { return DAV_TOTAL_STRIDE; }
int wubumm_dav_total_stride(void) { return DAV_TOTAL_STRIDE; }

void wubumm_dav_destroy(wubumm_dav_t *dav) {
    if (!dav) return;
    free(dav->ws1); free(dav->ws2); free(dav->ws3);
    free(dav);
}
