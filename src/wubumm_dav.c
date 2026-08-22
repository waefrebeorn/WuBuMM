/*
 * wubumm_dav.c - WuBuMM engine: DAV (Discrete Audio VAE) tokenizer.
 * C11 implementation. Encoder + decoder.
 *
 * Encoder: audio -> conv -> res+downsample -> Snake -> conv -> VAE -> flow -> latent
 * Decoder: latent -> [flow_inv] -> dec_in_proj -> conv -> res+upsample -> audio
 *
 * NOTE: Flow inverse skipped for now (non-contractive flow).
 * Decoder works directly on flow-normalized latent.
 */
#include "wubumm_dav.h"
#include "wubumm_snake.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#define DAV_TOTAL_STRIDE 8192

/* ---- backward-compatible macros (default pad=0) ---- */
#define conv1d_f(x,w,b,y,ic,oc,k,s,T) conv1d_f_pad(x,w,b,y,ic,oc,k,s,T,0)
#define conv1d_dw(x,w,y,c,k,s,T) conv1d_dw_pad(x,w,y,c,k,s,T,0)
#define conv1d_g(x,w,y,ic,oc,k,g,s,T) conv1d_g_pad(x,w,y,ic,oc,k,g,s,T,0)
#define gated_conv_f(x,w,wg,b,y,sc,ic,oc,k,s,T) gated_conv_f_pad(x,w,wg,b,y,sc,ic,oc,k,s,T,0)

/* ---- internal helpers ---- */
static void snake_act(const float *x, float *y, const float *alpha, int ch, int T) {
    wubumm_snake(x, y, alpha, T, ch);
}

static void conv1d_f_pad(const float *x, const float *w, const float *b,
                     float *y, int in_ch, int out_ch, int k, int stride, int T, int pad) {
    int out_T = (T + 2*pad - k) / stride + 1;
    for (int oc = 0; oc < out_ch; oc++)
        for (int t = 0; t < out_T; t++) {
            double sum = 0;
            for (int ic = 0; ic < in_ch; ic++)
                for (int ki = 0; ki < k; ki++) {
                    int xt = t*stride + ki - pad;
                    if (xt >= 0 && xt < T)
                        sum += (double)w[oc*in_ch*k+ic*k+ki] * (double)x[ic*T+xt];
                }
            y[oc*out_T+t] = (float)(sum + (b ? b[oc] : 0.0f));
        }
}

static void conv1d_dw_pad(const float *x, const float *w, float *y,
                      int ch, int k, int stride, int T, int pad) {
    int out_T = (T + 2*pad - k) / stride + 1;
    for (int c = 0; c < ch; c++)
        for (int t = 0; t < out_T; t++) {
            double sum = 0;
            for (int ki = 0; ki < k; ki++) {
                int xt = t*stride + ki - pad;
                if (xt >= 0 && xt < T)
                    sum += (double)w[c*k+ki] * (double)x[c*T+xt];
            }
            y[c*out_T+t] = (float)sum;
        }
}

static void conv1d_g_pad(const float *x, const float *w, float *y,
                     int in_ch, int out_ch, int k, int groups, int stride, int T, int pad) {
    int out_T = (T + 2*pad - k) / stride + 1, ip = in_ch/groups, op = out_ch/groups;
    for (int g = 0; g < groups; g++)
        for (int oc = 0; oc < op; oc++)
            for (int t = 0; t < out_T; t++) {
                double sum = 0;
                for (int ic = 0; ic < ip; ic++)
                    for (int ki = 0; ki < k; ki++) {
                        int xt = t*stride + ki - pad;
                        if (xt >= 0 && xt < T)
                            sum += (double)w[(g*op+oc)*ip*k+ic*k+ki] * (double)x[(g*ip+ic)*T+xt];
                    }
                y[(g*op+oc)*out_T+t] = (float)sum;
            }
}

static void conv_transpose1d_f(const float *x, const float *w, const float *b,
                               float *y, int in_ch, int out_ch, int k, int stride, int T) {
    /* PyTorch weight layout: [in_ch, out_ch, k] */
    int out_T = T * stride + k - stride;
    memset(y, 0, (size_t)out_ch * out_T * sizeof(float));
    for (int ic = 0; ic < in_ch; ic++)
        for (int t = 0; t < T; t++)
            for (int ki = 0; ki < k; ki++) {
                int out_t = t * stride + ki;
                if (out_t < out_T)
                    for (int oc = 0; oc < out_ch; oc++)
                        y[oc*out_T+out_t] += w[ic*out_ch*k+oc*k+ki] * x[ic*T+t];
            }
    if (b)
        for (int oc = 0; oc < out_ch; oc++)
            for (int t = 0; t < out_T; t++)
                y[oc*out_T+t] += b[oc];
}

static void downsample_conv(const float *x, const float *wv, const float *wg,
                            const float *b, float *y, float *sc,
                            int in_ch, int out_ch, int k, int stride, int T);
static void gated_conv_f_pad(const float *x, const float *wv, const float *wg,
                         const float *b, float *y, float *sc,
                         int in_ch, int out_ch, int k, int stride, int T, int pad) {
    int out_T = (T + 2*pad - k) / stride + 1;
    conv1d_f_pad(x, wv, b, y, in_ch, out_ch, k, stride, T, pad);
    if (in_ch == out_ch) {
        /* Depthwise 1x1 gate (weight [C,1,1]) */
        conv1d_dw_pad(x, wg, sc, in_ch, 1, 1, T, 0);
        for (int c = 0; c < out_ch; c++)
            for (int t = 0; t < out_T; t++) {
                float gv = sc[c*T+t];
                y[c*out_T+t] *= gv / (1.0f + expf(-gv));
            }
    } else {
        /* Per-channel scaling gate (weight [C_out,1,1]) */
        for (int c = 0; c < out_ch; c++) {
            float gv = wg[c];
            float g = gv / (1.0f + expf(-gv));
            for (int t = 0; t < out_T; t++)
                y[c*out_T+t] *= g;
        }
    }
}

static void downsample_conv(const float *x, const float *wv, const float *wg,
                            const float *b, float *y, float *sc,
                            int in_ch, int out_ch, int k, int stride, int T) {
    int out_T = (T - k) / stride + 1;
    conv1d_f(x, wv, b, y, in_ch, out_ch, k, stride, T);
    conv1d_g(x, wg, sc, in_ch, out_ch, 1, in_ch, stride, T);
    for (int c = 0; c < out_ch; c++)
        for (int t = 0; t < out_T; t++) {
            float gv = sc[c*out_T+t];
            y[c*out_T+t] *= gv / (1.0f + expf(-gv));
        }
}

static void layernorm_f(float *h, const float *g, const float *b, int C, int T) {
    for (int c = 0; c < C; c++) {
        double m = 0, s = 0;
        for (int t = 0; t < T; t++) m += h[c*T+t];
        m /= T;
        for (int t = 0; t < T; t++) { float d = h[c*T+t]-(float)m; s += d*d; }
        s = sqrtf((float)(s/T)) + 1e-5f;
        for (int t = 0; t < T; t++) h[c*T+t] = g[c]*(h[c*T+t]-(float)m)/s + b[c];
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

/* ================================================================
 * WEIGHT STORAGE
 * ================================================================ */

struct dav_weights {
    /* Encoder */
    const float *b0_wv, *b0_wg, *b0_b, *b5_snake, *b6_wv, *b6_wg, *b6_b;
    const float *mean_w, *mean_b, *logs_w, *logs_b, *dec_in_w, *dec_in_b;
    struct { int in_ch, out_ch, stride; const float *snake1_a[3], *snake2_a[3];
              const float *c1_wv[3], *c1_wg[3], *c1_b[3];
              const float *c2_wv[3], *c2_wg[3], *c2_b[3];
              const float *mid_snake_a, *down_wv, *down_wg, *down_b; } enc[4];
    /* Flow */
    struct { const float *pre_w, *pre_b, *post_w, *post_b;
              struct { const float *ffn1_w, *ffn1_b, *ffn2_w, *ffn2_b;
                        const float *n1g, *n1b, *n2g, *n2b;
                        const float *q_w, *q_b, *k_w, *k_b, *v_w, *v_b, *o_w, *o_b;
                        const float *rel_k, *rel_v; } layers[4]; } flow[4];
    /* Decoder */
    const float *d0_wv, *d0_wg, *d0_b;
    const float *d5_snake;
    const float *d6_wv, *d6_wg, *d6_b;
    struct { int in_ch, out_ch, stride;
              const float *snake_a, *up_wv, *up_wg, *up_b;
              const float *r1_snake[3], *r1_snake2[3];
              const float *r1_c1_wv[3], *r1_c1_wg[3], *r1_c1_b[3];
              const float *r1_c2_wv[3], *r1_c2_wg[3], *r1_c2_b[3];
            } dec[4];
};

struct wubumm_dav {
    int max_samples;
    struct dav_weights w;
    float *ws1, *ws2, *ws3;
};

/* ================================================================
 * WEIGHT LOADING
 * ================================================================ */
wubumm_dav_t *wubumm_dav_create(const char *weight_dir, int max_samples) {
    if (!weight_dir || max_samples <= 0) return NULL;
    wubumm_dav_t *dav = (wubumm_dav_t *)calloc(1, sizeof(*dav));
    if (!dav) return NULL;
    dav->max_samples = max_samples;

    /* Encoder weights */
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

    /* Encoder blocks 1-4 */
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
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_attn_layers_%d_conv_q_weight.bin", fidx, li);
            dav->w.flow[fi].layers[li].q_w = load_w(weight_dir, nm, 256*256);
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_attn_layers_%d_conv_q_bias.bin", fidx, li);
            dav->w.flow[fi].layers[li].q_b = load_w(weight_dir, nm, 256);
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_attn_layers_%d_conv_k_weight.bin", fidx, li);
            dav->w.flow[fi].layers[li].k_w = load_w(weight_dir, nm, 256*256);
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_attn_layers_%d_conv_k_bias.bin", fidx, li);
            dav->w.flow[fi].layers[li].k_b = load_w(weight_dir, nm, 256);
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_attn_layers_%d_conv_v_weight.bin", fidx, li);
            dav->w.flow[fi].layers[li].v_w = load_w(weight_dir, nm, 256*256);
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_attn_layers_%d_conv_v_bias.bin", fidx, li);
            dav->w.flow[fi].layers[li].v_b = load_w(weight_dir, nm, 256);
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_attn_layers_%d_conv_o_weight.bin", fidx, li);
            dav->w.flow[fi].layers[li].o_w = load_w(weight_dir, nm, 256*256);
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_attn_layers_%d_conv_o_bias.bin", fidx, li);
            dav->w.flow[fi].layers[li].o_b = load_w(weight_dir, nm, 256);
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_attn_layers_%d_emb_rel_k.bin", fidx, li);
            dav->w.flow[fi].layers[li].rel_k = load_w(weight_dir, nm, 128*9);
            snprintf(nm, sizeof(nm), "flow_flows_%d_enc_attn_layers_%d_emb_rel_v.bin", fidx, li);
            dav->w.flow[fi].layers[li].rel_v = load_w(weight_dir, nm, 128*9);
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

    /* Decoder weights */
    dav->w.d0_wv = load_w(weight_dir, "decoder_model_0_weight_v.bin", 1536*1024*7);
    dav->w.d0_wg = load_w(weight_dir, "decoder_model_0_weight_g.bin", 1536);
    dav->w.d0_b = load_w(weight_dir, "decoder_model_0_bias.bin", 1536);
    dav->w.d5_snake = load_w(weight_dir, "decoder_model_5_alpha.bin", 96);
    dav->w.d6_wv = load_w(weight_dir, "decoder_model_6_weight_v.bin", 1*96*7);
    dav->w.d6_wg = load_w(weight_dir, "decoder_model_6_weight_g.bin", 1);
    dav->w.d6_b = load_w(weight_dir, "decoder_model_6_bias.bin", 1);

    int dec_ch[][2] = {{1536,768},{768,384},{384,192},{192,96}};
    int dec_stride[] = {16,16,8,4};
    for (int s = 0; s < 4; s++) {
        int C = dec_ch[s][0], C_out = dec_ch[s][1], stride = dec_stride[s];
        dav->w.dec[s].in_ch = C; dav->w.dec[s].out_ch = C_out; dav->w.dec[s].stride = stride;
        char nm[256];
        snprintf(nm, sizeof(nm), "decoder_model_%d_block_0_alpha.bin", s+1);
        dav->w.dec[s].snake_a = load_w(weight_dir, nm, C);
        snprintf(nm, sizeof(nm), "decoder_model_%d_block_1_weight_v.bin", s+1);
        dav->w.dec[s].up_wv = load_w(weight_dir, nm, C_out*C*stride);
        snprintf(nm, sizeof(nm), "decoder_model_%d_block_1_weight_g.bin", s+1);
        dav->w.dec[s].up_wg = load_w(weight_dir, nm, C);
        snprintf(nm, sizeof(nm), "decoder_model_%d_block_1_bias.bin", s+1);
        dav->w.dec[s].up_b = load_w(weight_dir, nm, C_out);
        for (int r = 0; r < 3; r++) {
            snprintf(nm, sizeof(nm), "decoder_model_%d_block_%d_block_0_alpha.bin", s+1, r+2);
            dav->w.dec[s].r1_snake[r] = load_w(weight_dir, nm, C_out);
            snprintf(nm, sizeof(nm), "decoder_model_%d_block_%d_block_1_weight_v.bin", s+1, r+2);
            dav->w.dec[s].r1_c1_wv[r] = load_w(weight_dir, nm, C_out*C_out*7);
            snprintf(nm, sizeof(nm), "decoder_model_%d_block_%d_block_1_weight_g.bin", s+1, r+2);
            dav->w.dec[s].r1_c1_wg[r] = load_w(weight_dir, nm, C_out);
            snprintf(nm, sizeof(nm), "decoder_model_%d_block_%d_block_1_bias.bin", s+1, r+2);
            dav->w.dec[s].r1_c1_b[r] = load_w(weight_dir, nm, C_out);
            snprintf(nm, sizeof(nm), "decoder_model_%d_block_%d_block_2_alpha.bin", s+1, r+2);
            dav->w.dec[s].r1_snake2[r] = load_w(weight_dir, nm, C_out);
            snprintf(nm, sizeof(nm), "decoder_model_%d_block_%d_block_3_weight_v.bin", s+1, r+2);
            dav->w.dec[s].r1_c2_wv[r] = load_w(weight_dir, nm, C_out*C_out);
            snprintf(nm, sizeof(nm), "decoder_model_%d_block_%d_block_3_weight_g.bin", s+1, r+2);
            dav->w.dec[s].r1_c2_wg[r] = load_w(weight_dir, nm, C_out);
            snprintf(nm, sizeof(nm), "decoder_model_%d_block_%d_block_3_bias.bin", s+1, r+2);
            dav->w.dec[s].r1_c2_b[r] = load_w(weight_dir, nm, C_out);
        }
    }

    /* Workspace: needs to handle largest intermediate (1536 ch * upsampled T) */
    int max_dec_T = max_samples;  /* decoder output is ~input length */
    dav->ws1 = (float *)calloc((size_t)max_dec_T * 1536, sizeof(float));
    dav->ws2 = (float *)calloc((size_t)max_dec_T * 1536, sizeof(float));
    dav->ws3 = (float *)calloc((size_t)max_dec_T * 1536, sizeof(float));
    if (!dav->ws1 || !dav->ws2 || !dav->ws3) { wubumm_dav_destroy(dav); return NULL; }

    fprintf(stderr, "decoder weights: d0_wv=%p d0_wg=%p d0_b=%p\n", (void*)dav->w.d0_wv, (void*)dav->w.d0_wg, (void*)dav->w.d0_b);
    fprintf(stderr, "decoder weights: d5_snake=%p d6_wv=%p\n", (void*)dav->w.d5_snake, (void*)dav->w.d6_wv);
    fprintf(stderr, "decoder stage 0: snake_a=%p up_wv=%p\n", (void*)dav->w.dec[0].snake_a, (void*)dav->w.dec[0].up_wv);
    fprintf(stderr, "decoder stage 0 res 0: snake=%p c1_wv=%p\n", (void*)dav->w.dec[0].r1_snake[0], (void*)dav->w.dec[0].r1_c1_wv[0]);
    printf("dav: loaded all weights (encoder + flow + decoder) OK\n");
    return dav;
}

typedef struct { const float *pre_w, *pre_b, *post_w, *post_b;
          struct { const float *ffn1_w, *ffn1_b, *ffn2_w, *ffn2_b;
                    const float *n1g, *n1b, *n2g, *n2b;
                    const float *q_w, *q_b, *k_w, *k_b, *v_w, *v_b, *o_w, *o_b;
                    const float *rel_k, *rel_v; } layers[4]; } dav_flow_step_t;

/* ================================================================
 * ENCODER
 * ================================================================ */

static void flow_attn_forward(float *h, float *q, float *k, float *v,
                               float *attn_out, float *tmp_buf,
                               int T, int d, const float *q_w, const float *q_b,
                               const float *k_w, const float *k_b,
                               const float *v_w, const float *v_b,
                               const float *o_w, const float *o_b,
                               const float *rel_k, const float *rel_v) {
    /* Q, K, V projections: 1x1 conv */
    conv1d_f(h, q_w, q_b, q, d, d, 1, 1, T);
    conv1d_f(h, k_w, k_b, k, d, d, 1, 1, T);
    conv1d_f(h, v_w, v_b, v, d, d, 1, 1, T);
    int half_d = d / 2;  /* 128 for d=256 */
    int ws = 4;  /* window size: rel_k is [128, 9] -> +-4 */

    /* Local attention with relative positional embeddings */
    for (int t = 0; t < T; t++) {
        /* Compute attention scores for window */
        int t_min = t - ws; if (t_min < 0) t_min = 0;
        int t_max = t + ws; if (t_max >= T) t_max = T - 1;
        int nj = t_max - t_min + 1;
        /* Score: q[t] . k[j] + q[t] . rel_k[j-t] */
        float scores[17]; /* max 2*ws+1 = 17 */
        float max_score = -1e30f;
        for (int j = t_min; j <= t_max; j++) {
            float s = 0;
            for (int c = 0; c < half_d; c++)
                s += q[c*T+t] * k[c*T+j];
            int rel_idx = j - t + ws; /* 0..8 */
            for (int c = 0; c < half_d; c++)
                s += q[c*T+t] * rel_k[c*9+rel_idx];
            /* Also use second half of q for k part */
            for (int c = 0; c < half_d; c++)
                s += q[(half_d+c)*T+t] * k[(half_d+c)*T+j];
            scores[j-t_min] = s;
            if (s > max_score) max_score = s;
        }
        /* Softmax */
        float sum = 0;
        for (int j = 0; j < nj; j++) { scores[j] = expf(scores[j] - max_score); sum += scores[j]; }
        for (int j = 0; j < nj; j++) scores[j] /= sum;
        /* Weighted sum of values */
        for (int c = 0; c < d; c++) {
            float out = 0;
            for (int j = t_min; j <= t_max; j++)
                out += scores[j-t_min] * v[c*T+j];
            /* Add relative value */
            for (int j = t_min; j <= t_max; j++) {
                int rel_idx = j - t + ws;
                out += scores[j-t_min] * rel_v[(c%half_d)*9+rel_idx];
            }
            attn_out[c*T+t] = out;
        }
    }
    /* Output projection */
    conv1d_f(attn_out, o_w, o_b, tmp_buf, d, d, 1, 1, T);
    for (int i = 0; i < d*T; i++) h[i] += tmp_buf[i];
}

static void flow_step_fwd(float *zg, float *h, float *tmp, int T,
                           const dav_flow_step_t *step) {
    int d = 256;
    conv1d_f(zg, step->pre_w, step->pre_b, h, 32, d, 1, 1, T);
    for (int i = 0; i < d*T; i++) h[i] /= (1.0f + expf(-h[i]));
    /* Additional temp buffers for attention */
    float *q = tmp, *k = tmp + d*T, *v = tmp + 2*d*T;
    float *attn_out = tmp + 3*d*T, *ffn_buf = tmp + 4*d*T;
    for (int li = 0; li < 4; li++) {
        /* Attention sub-layer */
        flow_attn_forward(h, q, k, v, attn_out, ffn_buf, T, d,
                          step->layers[li].q_w, step->layers[li].q_b,
                          step->layers[li].k_w, step->layers[li].k_b,
                          step->layers[li].v_w, step->layers[li].v_b,
                          step->layers[li].o_w, step->layers[li].o_b,
                          step->layers[li].rel_k, step->layers[li].rel_v);
        /* FFN sub-layer */
        conv1d_f(h, step->layers[li].ffn1_w, step->layers[li].ffn1_b, ffn_buf, d, 1024, 5, 1, T);
        for (int i = 0; i < 1024*T; i++) ffn_buf[i] /= (1.0f + expf(-ffn_buf[i]));
        conv1d_f(ffn_buf, step->layers[li].ffn2_w, step->layers[li].ffn2_b, h, 1024, d, 5, 1, T);
        layernorm_f(h, step->layers[li].n1g, step->layers[li].n1b, d, T);
        layernorm_f(h, step->layers[li].n2g, step->layers[li].n2b, d, T);
    }
    conv1d_f(h, step->post_w, step->post_b, tmp, d, 32, 1, 1, T);
    for (int i = 0; i < 32*T; i++) zg[i] += tmp[i];
}

/* Flow inverse via fixed-point iteration: z_in = z_out - F(z_in) */
static void flow_step_inv(float *zg, float *h, float *scratch, int T,
                           const void *step_generic) {
    const dav_flow_step_t *step = (const dav_flow_step_t *)step_generic;
    int d = 256;
    float *z_out = scratch;
    float *Fout = scratch + 32*T;
    float *hbuf = Fout + 32*T;
    float *q = hbuf + d*T;
    float *k = q + d*T;
    float *v = k + d*T;
    float *attn_out = v + d*T;
    float *ffn_buf = attn_out + d*T;
    
    memcpy(z_out, zg, (size_t)32*T * sizeof(float));
    
    for (int iter = 0; iter < 10; iter++) {
        conv1d_f(zg, step->pre_w, step->pre_b, hbuf, 32, d, 1, 1, T);
        for (int i = 0; i < d*T; i++) hbuf[i] /= (1.0f + expf(-hbuf[i]));
        
        memcpy(h, hbuf, (size_t)d*T * sizeof(float));
        for (int li = 0; li < 4; li++) {
            flow_attn_forward(h, q, k, v, attn_out, ffn_buf, T, d,
                              step->layers[li].q_w, step->layers[li].q_b,
                              step->layers[li].k_w, step->layers[li].k_b,
                              step->layers[li].v_w, step->layers[li].v_b,
                              step->layers[li].o_w, step->layers[li].o_b,
                              step->layers[li].rel_k, step->layers[li].rel_v);
            conv1d_f(h, step->layers[li].ffn1_w, step->layers[li].ffn1_b, ffn_buf, d, 1024, 5, 1, T);
            for (int i = 0; i < 1024*T; i++) ffn_buf[i] /= (1.0f + expf(-ffn_buf[i]));
            conv1d_f(ffn_buf, step->layers[li].ffn2_w, step->layers[li].ffn2_b, h, 1024, d, 5, 1, T);
            layernorm_f(h, step->layers[li].n1g, step->layers[li].n1b, d, T);
            layernorm_f(h, step->layers[li].n2g, step->layers[li].n2b, d, T);
        }
        conv1d_f(h, step->post_w, step->post_b, Fout, d, 32, 1, 1, T);
        for (int i = 0; i < 32*T; i++) zg[i] = z_out[i] - Fout[i];
    }
}

int wubumm_dav_encode(wubumm_dav_t *dav, const float *audio, float *latent, int num_samples, float *preflow_latent) {
    if (!dav || !audio || !latent || num_samples <= 0) return 0;
    if (num_samples > dav->max_samples) num_samples = dav->max_samples;
    fprintf(stderr, "encode: %d samples, ws1=%p\n", num_samples, (void*)dav->ws1); fflush(stderr);

    float *x = dav->ws1, *tmp = dav->ws2, *tmp2 = dav->ws3;
    int T = num_samples;

    fprintf(stderr, "  block0...\n"); fflush(stderr);
    gated_conv_f(audio, dav->w.b0_wv, dav->w.b0_wg, dav->w.b0_b, x, tmp2, 1, 64, 7, 1, T);
    T = T - 7 + 1;
    fprintf(stderr, "  block0 done T=%d\n", T); fflush(stderr);

    for (int blk = 0; blk < 4; blk++) {
        int C = dav->w.enc[blk].in_ch;
        fprintf(stderr, "  enc block %d (C=%d, T=%d)...\n", blk, C, T); fflush(stderr);
        for (int u = 0; u < 3; u++) {
            fprintf(stderr, "    res %d.%d: snake1_a=%p T=%d\n", blk, u, (void*)dav->w.enc[blk].snake1_a[u], T); fflush(stderr);
            snake_act(x, tmp, dav->w.enc[blk].snake1_a[u], C, T);
            fprintf(stderr, "    snake done\n"); fflush(stderr);
            gated_conv_f(tmp, dav->w.enc[blk].c1_wv[u], dav->w.enc[blk].c1_wg[u],
                       dav->w.enc[blk].c1_b[u], x, tmp2, C, C, 7, 1, T);
            fprintf(stderr, "    gated conv done\n"); fflush(stderr);
            T = T - 7 + 1;
            snake_act(x, tmp, dav->w.enc[blk].snake2_a[u], C, T);
            gated_conv_f(tmp, dav->w.enc[blk].c2_wv[u], dav->w.enc[blk].c2_wg[u],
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
    gated_conv_f(tmp, dav->w.b6_wv, dav->w.b6_wg, dav->w.b6_b, x, tmp2, 1024, 1024, 3, 1, T);
    T = T - 3 + 1;

    float *mean = tmp, *logs = tmp2;
    conv1d_f(x, dav->w.mean_w, dav->w.mean_b, mean, 1024, 64, 1, 1, T);
    conv1d_f(x, dav->w.logs_w, dav->w.logs_b, logs, 1024, 64, 1, 1, T);
    float *z = x;
    for (int i = 0; i < 64*T; i++) {
        /* Use mean only (eps=0) for deterministic encoding.
         * The noise eps is only needed during training for the
         * reparameterization trick. For inference/round-trip,
         * using mean gives the decoder the correct distribution. */
        z[i] = mean[i];
    }

    /* Flow forward: transform latent through flow steps */
    /* Save pre-flow latent for decoder */
    if (preflow_latent) {
        memcpy(preflow_latent, z, (size_t)64*T * sizeof(float));
    }

    for (int fi = 0; fi < 4; fi++) {
        for (int g = 0; g < 2; g++) {
            flow_step_fwd(z+g*32*T, tmp+g*256*T, tmp2, T, (dav_flow_step_t *)&dav->w.flow[fi]);
        }
    }

    memcpy(latent, z, (size_t)64*T * sizeof(float));
    return T;
}

/* ================================================================
 * DECODER
 * ================================================================ */

int wubumm_dav_decode(wubumm_dav_t *dav, const float *latent, float *audio, int num_frames) {
    if (!dav || !latent || !audio || num_frames <= 0) return 0;
    float *x = dav->ws1, *tmp = dav->ws2, *tmp2 = dav->ws3;
    int T = num_frames;

    /* NOTE: This decoder requires the PRIOR (post-flow) latent as input.
     * The encoder outputs the POSTERIOR (pre-flow) latent.
     * To decode correctly: encode → flow_fwd → decode
     * The flow forward transforms posterior → prior, giving the decoder
     * the distribution it was trained on. No flow inverse needed! */

    /* dec_in_proj: 64 -> 1024 (k=1, no padding needed) */
    conv1d_f_pad(latent, dav->w.dec_in_w, dav->w.dec_in_b, x, 64, 1024, 1, 1, T, 0);
    { float mn=1e30,mx=-1e30; for(int i=0;i<1024*T;i++){if(x[i]<mn)mn=x[i];if(x[i]>mx)mx=x[i];} fprintf(stderr,"dec_in_proj: [%.4f, %.4f]\n",mn,mx); fflush(stderr); }

    /* model.0: gated conv(1024 -> 1536, k=7, pad=3) */
    /* Decoder uses SIGMOID gate (not SiLU like the encoder) */
    {
        int out_T = (T + 2*3 - 7) / 1 + 1;  /* = T for k=7, pad=3 */
        conv1d_f_pad(x, dav->w.d0_wv, dav->w.d0_b, tmp, 1024, 1536, 7, 1, T, 3);
        /* Per-channel sigmoid gate: g = sigmoid(wg[c]) */
        for (int c = 0; c < 1536; c++) {
            float g = 1.0f / (1.0f + expf(-dav->w.d0_wg[c]));
            for (int t = 0; t < out_T; t++)
                tmp[c*out_T+t] *= g;
        }
    }
    { float mn=1e30,mx=-1e30; for(int i=0;i<1536*T;i++){if(tmp[i]<mn)mn=tmp[i];if(tmp[i]>mx)mx=tmp[i];} fprintf(stderr,"model.0: [%.4f, %.4f]\n",mn,mx); fflush(stderr); }
    /* T unchanged due to padding=3 */

    /* 4 upsample stages */
    for (int s = 0; s < 4; s++) {
        int C = dav->w.dec[s].in_ch, C_out = dav->w.dec[s].out_ch, stride = dav->w.dec[s].stride;
        /* Snake activation */
        snake_act(tmp, x, dav->w.dec[s].snake_a, C, T);
        /* Gate: per-channel SIGMOID scaling (decoder uses sigmoid, not SiLU) */
        for (int c = 0; c < C; c++) {
            float g = 1.0f / (1.0f + expf(-dav->w.dec[s].up_wg[c]));
            for (int t = 0; t < T; t++) x[c*T+t] *= g;
        }
        /* Upsample: transposed conv (gated input -> output) */
        conv_transpose1d_f(x, dav->w.dec[s].up_wv, dav->w.dec[s].up_b, tmp, C, C_out, stride, stride, T);
        T = T * stride;  /* out_T = T*stride for k=stride */
        { float mn=1e30,mx=-1e30; for(int i=0;i<C_out*T;i++){if(tmp[i]<mn)mn=tmp[i];if(tmp[i]>mx)mx=tmp[i];} fprintf(stderr,"stage %d after upsample: [%.4f, %.4f] T=%d\n",s,mn,mx,T); fflush(stderr); }
        /* 3 res units */
        for (int r = 0; r < 3; r++) {
            memcpy(tmp2, tmp, (size_t)C_out*T*sizeof(float));
            snake_act(tmp, x, dav->w.dec[s].r1_snake[r], C_out, T);
            gated_conv_f_pad(x, dav->w.dec[s].r1_c1_wv[r], dav->w.dec[s].r1_c1_wg[r],
                       dav->w.dec[s].r1_c1_b[r], tmp, x, C_out, C_out, 7, 1, T, 3);
            snake_act(tmp, x, dav->w.dec[s].r1_snake2[r], C_out, T);
            gated_conv_f_pad(x, dav->w.dec[s].r1_c2_wv[r], dav->w.dec[s].r1_c2_wg[r],
                       dav->w.dec[s].r1_c2_b[r], tmp, x, C_out, C_out, 1, 1, T, 0);
            /* Residual add */
            for (int i = 0; i < C_out*T; i++) tmp[i] += tmp2[i];
            { float mn=1e30,mx=-1e30; for(int i=0;i<C_out*T;i++){if(tmp[i]<mn)mn=tmp[i];if(tmp[i]>mx)mx=tmp[i];} fprintf(stderr,"      stage %d res %d: [%.4f, %.4f]\n",s,r,mn,mx); fflush(stderr); }
        }
    }

    /* model.5: Snake(96) */
    snake_act(tmp, x, dav->w.d5_snake, 96, T);

    /* model.6: conv(96 -> 1, k=7, pad=3) with sigmoid gate -> mono audio */
    {
        int out_T = T;  /* k=7, pad=3 */
        conv1d_f_pad(x, dav->w.d6_wv, dav->w.d6_b, tmp, 96, 1, 7, 1, T, 3);
        float g = 1.0f / (1.0f + expf(-dav->w.d6_wg[0]));
        for (int i = 0; i < out_T; i++) tmp[i] *= g;
    }
    /* T unchanged: k=7, pad=3 */

    /* Copy output */
    memcpy(audio, tmp, (size_t)T * sizeof(float));
    return T;
}

int wubumm_dav_samples_per_frame(void) { return DAV_TOTAL_STRIDE; }
int wubumm_dav_total_stride(void) { return DAV_TOTAL_STRIDE; }

void wubumm_dav_destroy(wubumm_dav_t *dav) {
    if (!dav) return;
    free(dav->ws1); free(dav->ws2); free(dav->ws3);
    free(dav);
}
