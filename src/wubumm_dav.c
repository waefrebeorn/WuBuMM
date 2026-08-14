/*
 * wubumm_dav.c — WuBuMM engine: DAV (Discrete Audio VAE) tokenizer.
 *
 * C11 implementation. Loads raw binary weights, runs encoder.
 * Architecture verified in PyTorch (tools/dav_extract.py).
 *
 * Encoder: gated_conv(1→64,k7) → 3×res(64)+down(64→128,s4) →
 *          3×res(128)+down(128→256,s8) → 3×res(256)+down(256→512,s16) →
 *          3×res(512)+down(512→1024,s16) → Snake(1024) → gated_conv(1024→1024,k3)
 * VAE: mean_proj + logs_proj → reparameterize
 * Flow: 4× [pre(groups=2) → 4×(attn/norm) → post(symmetric)]
 */
#include "wubumm_dav.h"
#include "wubumm_snake.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#define DAV_TOTAL_STRIDE 8192

/* ---- forward declarations ---- */
static void snake_act(const float *x, float *y, const float *alpha, int ch, int T);
static void conv1d_grouped(const float *x, const float *w, float *y,
                           int in_ch, int out_ch, int k, int groups, int stride, int T);
static void conv1d_depthwise(const float *x, const float *w, float *y,
                              int ch, int k, int stride, int T);

/* ---- local wrapper for snake activation ---- */
static void snake_act(const float *x, float *y, const float *alpha, int ch, int T) {
    wubumm_snake(x, y, alpha, T, ch);
}

/* ---- conv1d: W[out_ch,in_ch,k] · x[in_ch,T] → y[out_ch,T] ---- */
static void conv1d(const float *x, const float *w, const float *b,
                   float *y, int in_ch, int out_ch, int k, int stride, int T) {
    int out_T = (T - k) / stride + 1;
    for (int oc = 0; oc < out_ch; oc++) {
        for (int t = 0; t < out_T; t++) {
            double sum = 0;
            for (int ic = 0; ic < in_ch; ic++) {
                for (int ki = 0; ki < k; ki++) {
                    sum += (double)w[oc * in_ch * k + ic * k + ki] *
                           (double)x[ic * T + t * stride + ki];
                }
            }
            y[oc * out_T + t] = (float)(sum + (b ? b[oc] : 0.0f));
        }
    }
}

/* ---- depthwise conv1d: each channel filtered independently ---- */
static void conv1d_depthwise(const float *x, const float *w, float *y,
                              int ch, int k, int stride, int T) {
    int out_T = (T - k) / stride + 1;
    for (int c = 0; c < ch; c++) {
        for (int t = 0; t < out_T; t++) {
            double sum = 0;
            for (int ki = 0; ki < k; ki++) {
                sum += (double)w[c * k + ki] * (double)x[c * T + t * stride + ki];
            }
            y[c * out_T + t] = (float)sum;
        }
    }
}

/* ---- grouped conv1d: weight [out_ch, in_ch/groups, k] ---- */
static void conv1d_grouped(const float *x, const float *w, float *y,
                           int in_ch, int out_ch, int k, int groups,
                           int stride, int T) {
    int out_T = (T - k) / stride + 1;
    int in_per = in_ch / groups;
    int out_per = out_ch / groups;
    for (int g = 0; g < groups; g++) {
        for (int oc = 0; oc < out_per; oc++) {
            for (int t = 0; t < out_T; t++) {
                double sum = 0;
                for (int ic = 0; ic < in_per; ic++) {
                    for (int ki = 0; ki < k; ki++) {
                        sum += (double)w[(g * out_per + oc) * in_per * k + ic * k + ki] *
                               (double)x[(g * in_per + ic) * T + t * stride + ki];
                    }
                }
                y[(g * out_per + oc) * out_T + t] = (float)sum;
            }
        }
    }
}

/* ---- gated conv: y = conv(x,wv,b) * silu(gate(x,wg)) ----
 * scratch must hold out_ch * T floats for gate intermediate.
 * Gate computed at full T resolution, cropped to out_T. */
static void gated_conv(const float *x, const float *wv, const float *wg,
                       const float *b, float *y, float *scratch,
                       int in_ch, int out_ch, int k, int stride, int T) {
    int out_T = (T - k) / stride + 1;
    conv1d(x, wv, b, y, in_ch, out_ch, k, stride, T);
    if (in_ch == out_ch) {
        conv1d_depthwise(x, wg, scratch, in_ch, 1, 1, T);
    } else {
        conv1d_grouped(x, wg, scratch, in_ch, out_ch, 1, in_ch, 1, T);
    }
    for (int c = 0; c < out_ch; c++) {
        for (int t = 0; t < out_T; t++) {
            float gv = scratch[c * T + t];
            y[c * out_T + t] *= gv / (1.0f + expf(-gv));
        }
    }
}

/* ---- downsample conv: stride > 1 with grouped gate ---- */
static void downsample_conv(const float *x, const float *wv, const float *wg,
                            const float *b, float *y, float *scratch,
                            int in_ch, int out_ch, int k, int stride, int T) {
    int out_T = (T - k) / stride + 1;
    conv1d(x, wv, b, y, in_ch, out_ch, k, stride, T);
    conv1d_grouped(x, wg, scratch, in_ch, out_ch, 1, in_ch, stride, T);
    for (int c = 0; c < out_ch; c++) {
        for (int t = 0; t < out_T; t++) {
            float gv = scratch[c * out_T + t];
            y[c * out_T + t] *= gv / (1.0f + expf(-gv));
        }
    }
}

/* ---- weight loading ---- */
static float *load_w(const char *dir, const char *name, size_t n) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "dav: cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if ((size_t)sz != n * sizeof(float)) {
        fprintf(stderr, "dav: %s size mismatch: got %ld, expected %zu\n", name, sz, n * sizeof(float));
        fclose(f); return NULL;
    }
    float *buf = (float *)malloc(sz);
    if (!buf) { fclose(f); return NULL; }
    fread(buf, 1, sz, f);
    fclose(f);
    return buf;
}

/* ---- weight storage ---- */
struct dav_weights {
    const float *b0_wv, *b0_wg, *b0_b;
    const float *b5_snake, *b6_wv, *b6_wg, *b6_b;
    const float *mean_w, *mean_b, *logs_w, *logs_b;
    const float *dec_in_w, *dec_in_b;
    struct { int in_ch, out_ch, stride; const float *snake1_a[3], *snake2_a[3];
              const float *c1_wv[3], *c1_wg[3], *c1_b[3];
              const float *c2_wv[3], *c2_wg[3], *c2_b[3];
              const float *mid_snake_a, *down_wv, *down_wg, *down_b; } enc[4];
    struct { const float *pre_w, *pre_b, *post_w, *post_b;
              struct { int is_attn; const float *q_w, *q_b, *k_w, *k_b, *v_w, *v_b, *o_w, *o_b;
                        const float *ffn1_w, *ffn1_b, *ffn2_w, *ffn2_b;
                        const float *gamma, *beta; } layers[4]; } flow[4];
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
    dav->w.b0_wg = load_w(weight_dir, "encoder_block_0_weight_g.bin", 64*1*1);
    dav->w.b0_b = load_w(weight_dir, "encoder_block_0_bias.bin", 64);
    dav->w.b5_snake = load_w(weight_dir, "encoder_block_5_alpha.bin", 1*1024*1);
    dav->w.b6_wv = load_w(weight_dir, "encoder_block_6_weight_v.bin", 1024*1024*3);
    dav->w.b6_wg = load_w(weight_dir, "encoder_block_6_weight_g.bin", 1024*1*1);
    dav->w.b6_b = load_w(weight_dir, "encoder_block_6_bias.bin", 1024);
    dav->w.mean_w = load_w(weight_dir, "mean_proj_weight.bin", 64*1024*1);
    dav->w.mean_b = load_w(weight_dir, "mean_proj_bias.bin", 64);
    dav->w.logs_w = load_w(weight_dir, "logs_proj_weight.bin", 64*1024*1);
    dav->w.logs_b = load_w(weight_dir, "logs_proj_bias.bin", 64);
    dav->w.dec_in_w = load_w(weight_dir, "dec_in_proj_weight.bin", 1024*64*1);
    dav->w.dec_in_b = load_w(weight_dir, "dec_in_proj_bias.bin", 1024);
    if (!dav->w.b0_wv || !dav->w.b0_wg || !dav->w.b0_b || !dav->w.b5_snake ||
        !dav->w.b6_wv || !dav->w.b6_wg || !dav->w.b6_b || !dav->w.mean_w ||
        !dav->w.mean_b || !dav->w.logs_w || !dav->w.logs_b || !dav->w.dec_in_w || !dav->w.dec_in_b)
        goto fail;

    int enc_ch[] = {64, 128, 256, 512, 1024};
    int enc_stride[] = {4, 8, 16, 16};
    for (int blk = 0; blk < 4; blk++) {
        int C = enc_ch[blk], C_out = enc_ch[blk+1], stride = enc_stride[blk];
        dav->w.enc[blk].in_ch = C; dav->w.enc[blk].out_ch = C_out; dav->w.enc[blk].stride = stride;
        for (int u = 0; u < 3; u++) {
            char name[256];
            snprintf(name, sizeof(name), "encoder_block_%d_block_%d_block_0_alpha.bin", blk+1, u);
            dav->w.enc[blk].snake1_a[u] = load_w(weight_dir, name, C);
            snprintf(name, sizeof(name), "encoder_block_%d_block_%d_block_1_weight_v.bin", blk+1, u);
            dav->w.enc[blk].c1_wv[u] = load_w(weight_dir, name, C*C*7);
            snprintf(name, sizeof(name), "encoder_block_%d_block_%d_block_1_weight_g.bin", blk+1, u);
            dav->w.enc[blk].c1_wg[u] = load_w(weight_dir, name, C);
            snprintf(name, sizeof(name), "encoder_block_%d_block_%d_block_1_bias.bin", blk+1, u);
            dav->w.enc[blk].c1_b[u] = load_w(weight_dir, name, C);
            snprintf(name, sizeof(name), "encoder_block_%d_block_%d_block_2_alpha.bin", blk+1, u);
            dav->w.enc[blk].snake2_a[u] = load_w(weight_dir, name, C);
            snprintf(name, sizeof(name), "encoder_block_%d_block_%d_block_3_weight_v.bin", blk+1, u);
            dav->w.enc[blk].c2_wv[u] = load_w(weight_dir, name, C*C);
            snprintf(name, sizeof(name), "encoder_block_%d_block_%d_block_3_weight_g.bin", blk+1, u);
            dav->w.enc[blk].c2_wg[u] = load_w(weight_dir, name, C);
            snprintf(name, sizeof(name), "encoder_block_%d_block_%d_block_3_bias.bin", blk+1, u);
            dav->w.enc[blk].c2_b[u] = load_w(weight_dir, name, C);
            if (!dav->w.enc[blk].snake1_a[u] || !dav->w.enc[blk].c1_wv[u] || !dav->w.enc[blk].c1_wg[u] ||
                !dav->w.enc[blk].c1_b[u] || !dav->w.enc[blk].snake2_a[u] || !dav->w.enc[blk].c2_wv[u] ||
                !dav->w.enc[blk].c2_wg[u] || !dav->w.enc[blk].c2_b[u]) goto fail;
        }
        char name[256];
        snprintf(name, sizeof(name), "encoder_block_%d_block_3_alpha.bin", blk+1);
        dav->w.enc[blk].mid_snake_a = load_w(weight_dir, name, C);
        snprintf(name, sizeof(name), "encoder_block_%d_block_4_weight_v.bin", blk+1);
        dav->w.enc[blk].down_wv = load_w(weight_dir, name, C_out*C*stride);
        snprintf(name, sizeof(name), "encoder_block_%d_block_4_weight_g.bin", blk+1);
        dav->w.enc[blk].down_wg = load_w(weight_dir, name, C_out);
        snprintf(name, sizeof(name), "encoder_block_%d_block_4_bias.bin", blk+1);
        dav->w.enc[blk].down_b = load_w(weight_dir, name, C_out);
        if (!dav->w.enc[blk].mid_snake_a || !dav->w.enc[blk].down_wv || !dav->w.enc[blk].down_wg || !dav->w.enc[blk].down_b) goto fail;
    }

    /* Flow weights */
    for (int fi = 0; fi < 4; fi++) {
        int fidx = fi * 2;
        char name[256];
        snprintf(name, sizeof(name), "flow_flows_%d_pre_weight.bin", fidx);
        dav->w.flow[fi].pre_w = load_w(weight_dir, name, 256*32);
        snprintf(name, sizeof(name), "flow_flows_%d_pre_bias.bin", fidx);
        dav->w.flow[fi].pre_b = load_w(weight_dir, name, 256);
        snprintf(name, sizeof(name), "flow_flows_%d_post_weight.bin", fidx);
        dav->w.flow[fi].post_w = load_w(weight_dir, name, 32*256);
        snprintf(name, sizeof(name), "flow_flows_%d_post_bias.bin", fidx);
        dav->w.flow[fi].post_b = load_w(weight_dir, name, 32);
        if (!dav->w.flow[fi].pre_w || !dav->w.flow[fi].pre_b || !dav->w.flow[fi].post_w || !dav->w.flow[fi].post_b) goto fail;

        for (int li = 0; li < 4; li++) {
            snprintf(name, sizeof(name), "flow_flows_%d_enc_attn_layers_%d_conv_q_weight.bin", fidx, li);
            float *qw = load_w(weight_dir, name, 256*256);
            if (qw) {
                dav->w.flow[fi].layers[li].is_attn = 1;
                dav->w.flow[fi].layers[li].q_w = qw;
                snprintf(name, sizeof(name), "flow_flows_%d_enc_attn_layers_%d_conv_q_bias.bin", fidx, li);
                dav->w.flow[fi].layers[li].q_b = load_w(weight_dir, name, 256);
                snprintf(name, sizeof(name), "flow_flows_%d_enc_attn_layers_%d_conv_k_weight.bin", fidx, li);
                dav->w.flow[fi].layers[li].k_w = load_w(weight_dir, name, 256*256);
                snprintf(name, sizeof(name), "flow_flows_%d_enc_attn_layers_%d_conv_k_bias.bin", fidx, li);
                dav->w.flow[fi].layers[li].k_b = load_w(weight_dir, name, 256);
                snprintf(name, sizeof(name), "flow_flows_%d_enc_attn_layers_%d_conv_v_weight.bin", fidx, li);
                dav->w.flow[fi].layers[li].v_w = load_w(weight_dir, name, 256*256);
                snprintf(name, sizeof(name), "flow_flows_%d_enc_attn_layers_%d_conv_v_bias.bin", fidx, li);
                dav->w.flow[fi].layers[li].v_b = load_w(weight_dir, name, 256);
                snprintf(name, sizeof(name), "flow_flows_%d_enc_attn_layers_%d_conv_o_weight.bin", fidx, li);
                dav->w.flow[fi].layers[li].o_w = load_w(weight_dir, name, 256*256);
                snprintf(name, sizeof(name), "flow_flows_%d_enc_attn_layers_%d_conv_o_bias.bin", fidx, li);
                dav->w.flow[fi].layers[li].o_b = load_w(weight_dir, name, 256);
                if (!dav->w.flow[fi].layers[li].q_b || !dav->w.flow[fi].layers[li].k_w || !dav->w.flow[fi].layers[li].k_b ||
                    !dav->w.flow[fi].layers[li].v_w || !dav->w.flow[fi].layers[li].v_b || !dav->w.flow[fi].layers[li].o_w || !dav->w.flow[fi].layers[li].o_b) goto fail;
            } else {
                dav->w.flow[fi].layers[li].is_attn = 0;
                snprintf(name, sizeof(name), "flow_flows_%d_enc_ffn_layers_%d_conv_1_weight.bin", fidx, li);
                dav->w.flow[fi].layers[li].ffn1_w = load_w(weight_dir, name, 256*256*5);
                snprintf(name, sizeof(name), "flow_flows_%d_enc_ffn_layers_%d_conv_1_bias.bin", fidx, li);
                dav->w.flow[fi].layers[li].ffn1_b = load_w(weight_dir, name, 256);
                snprintf(name, sizeof(name), "flow_flows_%d_enc_ffn_layers_%d_conv_2_weight.bin", fidx, li);
                dav->w.flow[fi].layers[li].ffn2_w = load_w(weight_dir, name, 256*256*5);
                snprintf(name, sizeof(name), "flow_flows_%d_enc_ffn_layers_%d_conv_2_bias.bin", fidx, li);
                dav->w.flow[fi].layers[li].ffn2_b = load_w(weight_dir, name, 256);
                if (!dav->w.flow[fi].layers[li].ffn1_w || !dav->w.flow[fi].layers[li].ffn1_b ||
                    !dav->w.flow[fi].layers[li].ffn2_w || !dav->w.flow[fi].layers[li].ffn2_b) goto fail;
            }
            snprintf(name, sizeof(name), "flow_flows_%d_enc_norm_layers_2_%d_gamma.bin", fidx, li);
            dav->w.flow[fi].layers[li].gamma = load_w(weight_dir, name, 256);
            snprintf(name, sizeof(name), "flow_flows_%d_enc_norm_layers_2_%d_beta.bin", fidx, li);
            dav->w.flow[fi].layers[li].beta = load_w(weight_dir, name, 256);
            if (!dav->w.flow[fi].layers[li].gamma || !dav->w.flow[fi].layers[li].beta) goto fail;
        }
    }

    dav->ws1 = (float *)calloc((size_t)max_samples * 1024, sizeof(float));
    dav->ws2 = (float *)calloc((size_t)max_samples * 1024, sizeof(float));
    dav->ws3 = (float *)calloc((size_t)max_samples * 1024, sizeof(float));
    if (!dav->ws1 || !dav->ws2 || !dav->ws3) goto fail;

    printf("dav: loaded all weights OK\n");
    return dav;

fail:
    wubumm_dav_destroy(dav);
    return NULL;
}

int wubumm_dav_encode(wubumm_dav_t *dav, const float *audio, float *latent, int num_samples) {
    if (!dav || !audio || !latent || num_samples <= 0) return 0;
    if (num_samples > dav->max_samples) num_samples = dav->max_samples;

    float *x = dav->ws1, *tmp = dav->ws2, *tmp2 = dav->ws3;
    int T = num_samples;

    /* Block 0: gated conv(1→64, k=7) */
    gated_conv(audio, dav->w.b0_wv, dav->w.b0_wg, dav->w.b0_b, x, tmp2, 1, 64, 7, 1, T);
    T = T - 7 + 1;

    /* Blocks 1-4: 3× res + snake + downsample */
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

    /* Block 5: Snake(1024) */
    snake_act(x, tmp, dav->w.b5_snake, 1024, T);

    /* Block 6: gated conv(1024→1024, k=3) */
    if (T < 3) return 0;  /* audio too short */
    gated_conv(tmp, dav->w.b6_wv, dav->w.b6_wg, dav->w.b6_b, x, tmp2, 1024, 1024, 3, 1, T);
    T = T - 3 + 1;

    /* VAE reparameterization */
    float *mean = tmp, *logs = tmp2;
    conv1d(x, dav->w.mean_w, dav->w.mean_b, mean, 1024, 64, 1, 1, T);
    conv1d(x, dav->w.logs_w, dav->w.logs_b, logs, 1024, 64, 1, 1, T);
    float *z = x;
    for (int i = 0; i < 64 * T; i++) {
        float eps = ((float)(rand() % 1000) / 1000.0f - 0.5f) * 2.0f;
        z[i] = mean[i] + expf(0.5f * logs[i]) * eps;
    }

    /* Flow: 4 steps */
    for (int fi = 0; fi < 4; fi++) {
        float *h = tmp;
        /* Pre: groups=2 */
        for (int g = 0; g < 2; g++)
            conv1d(z + g * 32 * T, dav->w.flow[fi].pre_w, dav->w.flow[fi].pre_b,
                   h + g * 128 * T, 32, 128, 1, 1, T);
        for (int i = 0; i < 256 * T; i++) h[i] = h[i] / (1.0f + expf(-h[i]));

        for (int li = 0; li < 4; li++) {
            if (dav->w.flow[fi].layers[li].is_attn) {
                conv1d(h, dav->w.flow[fi].layers[li].o_w, dav->w.flow[fi].layers[li].o_b, tmp2, 256, 256, 1, 1, T);
                for (int i = 0; i < 256 * T; i++) h[i] += tmp2[i];
            } else {
                float *hin = tmp2;
                memcpy(hin, h, (size_t)256 * T * sizeof(float));
                conv1d(hin, dav->w.flow[fi].layers[li].ffn1_w, dav->w.flow[fi].layers[li].ffn1_b, h, 256, 256, 5, 1, T);
                for (int i = 0; i < 256 * T; i++) h[i] = h[i] / (1.0f + expf(-h[i]));
                conv1d(h, dav->w.flow[fi].layers[li].ffn2_w, dav->w.flow[fi].layers[li].ffn2_b, tmp2, 256, 256, 5, 1, T);
                for (int i = 0; i < 256 * T; i++) h[i] += tmp2[i];
            }
            const float *gamma = dav->w.flow[fi].layers[li].gamma;
            const float *beta = dav->w.flow[fi].layers[li].beta;
            for (int c = 0; c < 256; c++) {
                double m = 0, s = 0;
                for (int t2 = 0; t2 < T; t2++) m += h[c * T + t2];
                m /= T;
                for (int t2 = 0; t2 < T; t2++) { float d = h[c * T + t2] - m; s += d * d; }
                s = sqrtf((float)(s / T)) + 1e-5f;
                for (int t2 = 0; t2 < T; t2++)
                    h[c * T + t2] = gamma[c] * (h[c * T + t2] - (float)m) / s + beta[c];
            }
        }

        /* Post: symmetric add */
        float *post = tmp2;
        conv1d(h, dav->w.flow[fi].post_w, dav->w.flow[fi].post_b, post, 256, 32, 1, 1, T);
        for (int t2 = 0; t2 < T; t2++)
            for (int c = 0; c < 32; c++) {
                z[c * T + t2] += post[c * T + t2];
                z[(c + 32) * T + t2] += post[c * T + t2];
            }
    }

    memcpy(latent, z, (size_t)64 * T * sizeof(float));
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
    /* Free weights */
    free((void*)dav->w.b0_wv); free((void*)dav->w.b0_wg); free((void*)dav->w.b0_b);
    free((void*)dav->w.b5_snake); free((void*)dav->w.b6_wv); free((void*)dav->w.b6_wg); free((void*)dav->w.b6_b);
    free((void*)dav->w.mean_w); free((void*)dav->w.mean_b);
    free((void*)dav->w.logs_w); free((void*)dav->w.logs_b);
    free((void*)dav->w.dec_in_w); free((void*)dav->w.dec_in_b);
    for (int blk = 0; blk < 4; blk++) {
        for (int u = 0; u < 3; u++) {
            free((void*)dav->w.enc[blk].snake1_a[u]); free((void*)dav->w.enc[blk].c1_wv[u]);
            free((void*)dav->w.enc[blk].c1_wg[u]); free((void*)dav->w.enc[blk].c1_b[u]);
            free((void*)dav->w.enc[blk].snake2_a[u]); free((void*)dav->w.enc[blk].c2_wv[u]);
            free((void*)dav->w.enc[blk].c2_wg[u]); free((void*)dav->w.enc[blk].c2_b[u]);
        }
        free((void*)dav->w.enc[blk].mid_snake_a); free((void*)dav->w.enc[blk].down_wv);
        free((void*)dav->w.enc[blk].down_wg); free((void*)dav->w.enc[blk].down_b);
    }
    for (int fi = 0; fi < 4; fi++) {
        free((void*)dav->w.flow[fi].pre_w); free((void*)dav->w.flow[fi].pre_b);
        free((void*)dav->w.flow[fi].post_w); free((void*)dav->w.flow[fi].post_b);
        for (int li = 0; li < 4; li++) {
            if (dav->w.flow[fi].layers[li].is_attn) {
                free((void*)dav->w.flow[fi].layers[li].q_w); free((void*)dav->w.flow[fi].layers[li].q_b);
                free((void*)dav->w.flow[fi].layers[li].k_w); free((void*)dav->w.flow[fi].layers[li].k_b);
                free((void*)dav->w.flow[fi].layers[li].v_w); free((void*)dav->w.flow[fi].layers[li].v_b);
                free((void*)dav->w.flow[fi].layers[li].o_w); free((void*)dav->w.flow[fi].layers[li].o_b);
            } else {
                free((void*)dav->w.flow[fi].layers[li].ffn1_w); free((void*)dav->w.flow[fi].layers[li].ffn1_b);
                free((void*)dav->w.flow[fi].layers[li].ffn2_w); free((void*)dav->w.flow[fi].layers[li].ffn2_b);
            }
            free((void*)dav->w.flow[fi].layers[li].gamma); free((void*)dav->w.flow[fi].layers[li].beta);
        }
    }
    free(dav->ws1); free(dav->ws2); free(dav->ws3);
    free(dav);
}
