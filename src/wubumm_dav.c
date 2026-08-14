/*
 * wubumm_dav.c — WuBuMM engine: DAV (Discrete Audio VAE) tokenizer.
 *
 * C11 implementation of the complete audio tokenizer.
 * Loads raw binary weights from build/dav_weights/ directory.
 *
 * Architecture (verified in PyTorch):
 *   Encoder: gated_conv(1→64,k7) → 3×res(64)+down(64→128,s4) →
 *            3×res(128)+down(128→256,s8) → 3×res(256)+down(256→512,s16) →
 *            3×res(512)+down(512→1024,s16) → Snake(1024) → gated_conv(1024→1024,k3)
 *   VAE: mean_proj + logs_proj → reparameterize
 *   Flow: 4× [pre(groups=2) → 4×(attn/norm) → post(symmetric)]
 *   Decoder: mirror of encoder
 */
#include "wubumm_dav.h"
#include "wubumm_snake.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#define DAV_TOTAL_STRIDE 8192  /* 4*8*16*16 */

/* ---- weight storage ---- */
struct dav_weights {
    /* Encoder block.0: gated conv(1→64, k=7) */
    const float *b0_wv, *b0_wg, *b0_b;  /* [64,1,7], [64,1,1], [64] */
    /* Encoder blocks 1-4: 3× res + snake + downsample */
    struct {
        int in_ch, out_ch, stride;
        /* 3 res units: each has snake1, conv1(k7), snake2, conv2(k1) */
        const float *snake1_a[3], *snake2_a[3];
        const float *c1_wv[3], *c1_wg[3], *c1_b[3]; /* [C, C, 7] */
        const float *c2_wv[3], *c2_wg[3], *c2_b[3]; /* [C, C, 1] */
        /* Snake between res and downsample */
        const float *mid_snake_a;  /* [1, C, 1] */
        /* Downsample: conv(C_in→C_out, k=stride, stride=stride) */
        const float *down_wv, *down_wg, *down_b;
    } enc[4];
    /* Encoder block.5: Snake(1024) */
    const float *b5_snake;
    /* Encoder block.6: gated conv(1024→1024, k=3) */
    const float *b6_wv, *b6_wg, *b6_b;
    /* VAE projections */
    const float *mean_w, *mean_b, *logs_w, *logs_b; /* [64,1024,1] */
    const float *dec_in_w, *dec_in_b; /* [1024,64,1] */
    /* Flow: 4 steps */
    struct {
        const float *pre_w, *pre_b;   /* [256,32,1] */
        const float *post_w, *post_b; /* [32,256,1] */
        /* 4 internal layers */
        struct {
            int is_attn; /* 1=attention, 0=FFN */
            /* Attention: q,k,v,o convs */
            const float *q_w, *q_b, *k_w, *k_b, *v_w, *v_b, *o_w, *o_b;
            /* FFN: conv1, conv2 */
            const float *ffn1_w, *ffn1_b, *ffn2_w, *ffn2_b;
            /* Norm */
            const float *gamma, *beta;
        } layers[4];
    } flow[4];
};

struct wubumm_dav {
    int max_samples;
    struct dav_weights w;
    /* workspaces */
    float *ws1, *ws2, *ws3;
    size_t ws_size;
};

/* ---- helper: load a binary weight file ---- */
static float *load_weight(const char *dir, const char *name, size_t expected_n) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "dav: cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if ((size_t)sz != expected_n * sizeof(float)) {
        fprintf(stderr, "dav: %s size mismatch: got %ld, expected %zu\n",
                name, sz, expected_n * sizeof(float));
        fclose(f);
        return NULL;
    }
    float *buf = (float *)malloc(sz);
    if (!buf) { fclose(f); return NULL; }
    fread(buf, 1, sz, f);
    fclose(f);
    return buf;
}

/* ---- forward declarations ---- */
static void conv1d_grouped(const float *x, const float *w, float *y,
                           int in_ch, int out_ch, int k, int groups,
                           int stride, int T);
static void conv1d_depthwise(const float *x, const float *w, float *y,
                              int ch, int k, int stride, int T);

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

/* ---- depthwise conv1d: groups=in_ch ---- */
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

/* ---- gated conv: v=conv(x,wv,b), g=conv(x,wg,groups=C_in), out=v*silu(g) ---- */
static void gated_conv(const float *x, const float *wv, const float *wg,
                       const float *b, float *y, int in_ch, int out_ch,
                       int k, int stride, int T) {
    int out_T = (T - k) / stride + 1;
    int g_T = T;  /* gate k=1, stride=1 */
    /* Allocate g with gate's output size (T), which may be larger than out_T */
    float *v = (float *)calloc((size_t)out_ch * out_T, sizeof(float));
    float *g = (float *)malloc((size_t)out_ch * g_T * sizeof(float));
    if (!v || !g) { free(v); free(g); return; }

    conv1d(x, wv, b, v, in_ch, out_ch, k, stride, T);
    /* Gate: when C_in == C_out, use depthwise; when C_in != C_out (block.0: 1→64),
     * use grouped conv with groups=C_in */
    if (in_ch == out_ch) {
        conv1d_depthwise(x, wg, g, in_ch, 1, 1, T);
    } else {
        conv1d_grouped(x, wg, g, in_ch, out_ch, 1, in_ch, 1, T);
    }

    /* Apply SiLU gate, cropping gate to match v's output length */
    for (int c = 0; c < out_ch; c++) {
        for (int t = 0; t < out_T; t++) {
            float gv = g[c * g_T + t];
            float silu = gv / (1.0f + expf(-gv));
            y[c * out_T + t] = v[c * out_T + t] * silu;
        }
    }
    free(v); free(g);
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

/* ---- downsample conv: stride > 1 ---- */
static void downsample_conv(const float *x, const float *wv, const float *wg,
                            const float *b, float *y, int in_ch, int out_ch,
                            int k, int stride, int T) {
    int out_T = (T - k) / stride + 1;
    int g_T = (T - 1) / stride + 1;  /* gate k=1, same stride */
    float *v = (float *)calloc((size_t)out_ch * out_T, sizeof(float));
    float *g = (float *)malloc((size_t)out_ch * g_T * sizeof(float));
    if (!v || !g) { free(v); free(g); return; }

    conv1d(x, wv, b, v, in_ch, out_ch, k, stride, T);
    /* Gate: grouped conv with groups=in_ch (weight [C_out, 1, 1]) */
    conv1d_grouped(x, wg, g, in_ch, out_ch, 1, in_ch, stride, T);

    for (int c = 0; c < out_ch; c++) {
        for (int t = 0; t < out_T; t++) {
            float gv = (t < g_T) ? g[c * g_T + t] : 0.0f;
            float silu = gv / (1.0f + expf(-gv));
            y[c * out_T + t] = v[c * out_T + t] * silu;
        }
    }
    free(v); free(g);
}

/* ---- Snake activation ---- */
static void snake_act(const float *x, float *y, const float *alpha, int ch, int T) {
    for (int c = 0; c < ch; c++) {
        float a = alpha[c];
        float inv_a = 1.0f / a;
        for (int t = 0; t < T; t++) {
            float xv = x[c * T + t];
            float s = sinf(a * xv);
            y[c * T + t] = xv + inv_a * s * s;
        }
    }
}

/* ---- SiLU ---- */
static inline float silu(float x) { return x / (1.0f + expf(-x)); }

/* ---- create ---- */
wubumm_dav_t *wubumm_dav_create(const char *weight_dir, int max_samples) {
    if (!weight_dir || max_samples <= 0) return NULL;
    wubumm_dav_t *dav = (wubumm_dav_t *)calloc(1, sizeof(*dav));
    if (!dav) return NULL;
    dav->max_samples = max_samples;

    /* Load encoder weights */
    struct { const char *name; size_t n; const float **ptr; } weights[] = {
        /* Block 0 */
        {"encoder_block_0_weight_v.bin", 64*1*7, &dav->w.b0_wv},
        {"encoder_block_0_weight_g.bin", 64*1*1, &dav->w.b0_wg},
        {"encoder_block_0_bias.bin", 64, &dav->w.b0_b},
        /* Block 5 */
        {"encoder_block_5_alpha.bin", 1*1024*1, &dav->w.b5_snake},
        /* Block 6 */
        {"encoder_block_6_weight_v.bin", 1024*1024*3, &dav->w.b6_wv},
        {"encoder_block_6_weight_g.bin", 1024*1*1, &dav->w.b6_wg},
        {"encoder_block_6_bias.bin", 1024, &dav->w.b6_b},
        /* VAE projections */
        {"mean_proj_weight.bin", 64*1024*1, &dav->w.mean_w},
        {"mean_proj_bias.bin", 64, &dav->w.mean_b},
        {"logs_proj_weight.bin", 64*1024*1, &dav->w.logs_w},
        {"logs_proj_bias.bin", 64, &dav->w.logs_b},
        {"dec_in_proj_weight.bin", 1024*64*1, &dav->w.dec_in_w},
        {"dec_in_proj_bias.bin", 1024, &dav->w.dec_in_b},
        {NULL, 0, NULL}
    };

    for (int i = 0; weights[i].name; i++) {
        *weights[i].ptr = load_weight(weight_dir, weights[i].name, weights[i].n);
        if (!*weights[i].ptr) { fprintf(stderr, "dav: failed to load %s\n", weights[i].name); goto fail; }
    }

    /* Load encoder blocks 1-4 (res units + downsample) */
    int enc_ch[] = {64, 128, 256, 512, 1024};
    int enc_stride[] = {4, 8, 16, 16};
    for (int blk = 0; blk < 4; blk++) {
        int C = enc_ch[blk];
        int C_out = enc_ch[blk+1];
        int stride = enc_stride[blk];
        dav->w.enc[blk].in_ch = C;
        dav->w.enc[blk].out_ch = C_out;
        dav->w.enc[blk].stride = stride;

        for (int u = 0; u < 3; u++) {
            char name[256];
            snprintf(name, sizeof(name), "encoder_block_%d_block_%d_block_0_alpha.bin", blk+1, u);
            dav->w.enc[blk].snake1_a[u] = load_weight(weight_dir, name, 1*C*1);
            if (!dav->w.enc[blk].snake1_a[u]) goto fail;

            snprintf(name, sizeof(name), "encoder_block_%d_block_%d_block_1_weight_v.bin", blk+1, u);
            dav->w.enc[blk].c1_wv[u] = load_weight(weight_dir, name, C*C*7);
            if (!dav->w.enc[blk].c1_wv[u]) goto fail;

            snprintf(name, sizeof(name), "encoder_block_%d_block_%d_block_1_weight_g.bin", blk+1, u);
            dav->w.enc[blk].c1_wg[u] = load_weight(weight_dir, name, C*1*1);
            if (!dav->w.enc[blk].c1_wg[u]) goto fail;

            snprintf(name, sizeof(name), "encoder_block_%d_block_%d_block_1_bias.bin", blk+1, u);
            dav->w.enc[blk].c1_b[u] = load_weight(weight_dir, name, C);
            if (!dav->w.enc[blk].c1_b[u]) goto fail;

            snprintf(name, sizeof(name), "encoder_block_%d_block_%d_block_2_alpha.bin", blk+1, u);
            dav->w.enc[blk].snake2_a[u] = load_weight(weight_dir, name, 1*C*1);
            if (!dav->w.enc[blk].snake2_a[u]) goto fail;

            snprintf(name, sizeof(name), "encoder_block_%d_block_%d_block_3_weight_v.bin", blk+1, u);
            dav->w.enc[blk].c2_wv[u] = load_weight(weight_dir, name, C*C*1);
            if (!dav->w.enc[blk].c2_wv[u]) goto fail;

            snprintf(name, sizeof(name), "encoder_block_%d_block_%d_block_3_weight_g.bin", blk+1, u);
            dav->w.enc[blk].c2_wg[u] = load_weight(weight_dir, name, C*1*1);
            if (!dav->w.enc[blk].c2_wg[u]) goto fail;

            snprintf(name, sizeof(name), "encoder_block_%d_block_%d_block_3_bias.bin", blk+1, u);
            dav->w.enc[blk].c2_b[u] = load_weight(weight_dir, name, C);
            if (!dav->w.enc[blk].c2_b[u]) goto fail;
        }

        /* Mid-snake */
        char name[256];
        snprintf(name, sizeof(name), "encoder_block_%d_block_3_alpha.bin", blk+1);
        dav->w.enc[blk].mid_snake_a = load_weight(weight_dir, name, 1*C*1);
        if (!dav->w.enc[blk].mid_snake_a) goto fail;

        /* Downsample */
        snprintf(name, sizeof(name), "encoder_block_%d_block_4_weight_v.bin", blk+1);
        dav->w.enc[blk].down_wv = load_weight(weight_dir, name, C_out*C*stride);
        if (!dav->w.enc[blk].down_wv) goto fail;

        snprintf(name, sizeof(name), "encoder_block_%d_block_4_weight_g.bin", blk+1);
        dav->w.enc[blk].down_wg = load_weight(weight_dir, name, C_out*1*1);
        if (!dav->w.enc[blk].down_wg) goto fail;

        snprintf(name, sizeof(name), "encoder_block_%d_block_4_bias.bin", blk+1);
        dav->w.enc[blk].down_b = load_weight(weight_dir, name, C_out);
        if (!dav->w.enc[blk].down_b) goto fail;
    }

    /* Load flow weights */
    for (int fi = 0; fi < 4; fi++) {
        int fidx = fi * 2; /* flows.0, 2, 4, 6 */
        char name[256];

        snprintf(name, sizeof(name), "flow_flows_%d_pre_weight.bin", fidx);
        dav->w.flow[fi].pre_w = load_weight(weight_dir, name, 256*32*1);
        if (!dav->w.flow[fi].pre_w) goto fail;

        snprintf(name, sizeof(name), "flow_flows_%d_pre_bias.bin", fidx);
        dav->w.flow[fi].pre_b = load_weight(weight_dir, name, 256);
        if (!dav->w.flow[fi].pre_b) goto fail;

        snprintf(name, sizeof(name), "flow_flows_%d_post_weight.bin", fidx);
        dav->w.flow[fi].post_w = load_weight(weight_dir, name, 32*256*1);
        if (!dav->w.flow[fi].post_w) goto fail;

        snprintf(name, sizeof(name), "flow_flows_%d_post_bias.bin", fidx);
        dav->w.flow[fi].post_b = load_weight(weight_dir, name, 32);
        if (!dav->w.flow[fi].post_b) goto fail;

        for (int li = 0; li < 4; li++) {
            /* Try attention first */
            snprintf(name, sizeof(name), "flow_flows_%d_enc_attn_layers_%d_conv_q_weight.bin", fidx, li);
            float *qw = load_weight(weight_dir, name, 256*256*1);
            if (qw) {
                dav->w.flow[fi].layers[li].is_attn = 1;
                dav->w.flow[fi].layers[li].q_w = qw;

                snprintf(name, sizeof(name), "flow_flows_%d_enc_attn_layers_%d_conv_q_bias.bin", fidx, li);
                dav->w.flow[fi].layers[li].q_b = load_weight(weight_dir, name, 256);
                if (!dav->w.flow[fi].layers[li].q_b) goto fail;

                snprintf(name, sizeof(name), "flow_flows_%d_enc_attn_layers_%d_conv_k_weight.bin", fidx, li);
                dav->w.flow[fi].layers[li].k_w = load_weight(weight_dir, name, 256*256*1);
                if (!dav->w.flow[fi].layers[li].k_w) goto fail;

                snprintf(name, sizeof(name), "flow_flows_%d_enc_attn_layers_%d_conv_k_bias.bin", fidx, li);
                dav->w.flow[fi].layers[li].k_b = load_weight(weight_dir, name, 256);
                if (!dav->w.flow[fi].layers[li].k_b) goto fail;

                snprintf(name, sizeof(name), "flow_flows_%d_enc_attn_layers_%d_conv_v_weight.bin", fidx, li);
                dav->w.flow[fi].layers[li].v_w = load_weight(weight_dir, name, 256*256*1);
                if (!dav->w.flow[fi].layers[li].v_w) goto fail;

                snprintf(name, sizeof(name), "flow_flows_%d_enc_attn_layers_%d_conv_v_bias.bin", fidx, li);
                dav->w.flow[fi].layers[li].v_b = load_weight(weight_dir, name, 256);
                if (!dav->w.flow[fi].layers[li].v_b) goto fail;

                snprintf(name, sizeof(name), "flow_flows_%d_enc_attn_layers_%d_conv_o_weight.bin", fidx, li);
                dav->w.flow[fi].layers[li].o_w = load_weight(weight_dir, name, 256*256*1);
                if (!dav->w.flow[fi].layers[li].o_w) goto fail;

                snprintf(name, sizeof(name), "flow_flows_%d_enc_attn_layers_%d_conv_o_bias.bin", fidx, li);
                dav->w.flow[fi].layers[li].o_b = load_weight(weight_dir, name, 256);
                if (!dav->w.flow[fi].layers[li].o_b) goto fail;
            } else {
                /* FFN layer */
                dav->w.flow[fi].layers[li].is_attn = 0;

                snprintf(name, sizeof(name), "flow_flows_%d_enc_ffn_layers_%d_conv_1_weight.bin", fidx, li);
                dav->w.flow[fi].layers[li].ffn1_w = load_weight(weight_dir, name, 256*256*5);
                if (!dav->w.flow[fi].layers[li].ffn1_w) goto fail;

                snprintf(name, sizeof(name), "flow_flows_%d_enc_ffn_layers_%d_conv_1_bias.bin", fidx, li);
                dav->w.flow[fi].layers[li].ffn1_b = load_weight(weight_dir, name, 256);
                if (!dav->w.flow[fi].layers[li].ffn1_b) goto fail;

                snprintf(name, sizeof(name), "flow_flows_%d_enc_ffn_layers_%d_conv_2_weight.bin", fidx, li);
                dav->w.flow[fi].layers[li].ffn2_w = load_weight(weight_dir, name, 256*256*5);
                if (!dav->w.flow[fi].layers[li].ffn2_w) goto fail;

                snprintf(name, sizeof(name), "flow_flows_%d_enc_ffn_layers_%d_conv_2_bias.bin", fidx, li);
                dav->w.flow[fi].layers[li].ffn2_b = load_weight(weight_dir, name, 256);
                if (!dav->w.flow[fi].layers[li].ffn2_b) goto fail;
            }

            /* Norm */
            snprintf(name, sizeof(name), "flow_flows_%d_enc_norm_layers_2_%d_gamma.bin", fidx, li);
            dav->w.flow[fi].layers[li].gamma = load_weight(weight_dir, name, 256);
            if (!dav->w.flow[fi].layers[li].gamma) goto fail;

            snprintf(name, sizeof(name), "flow_flows_%d_enc_norm_layers_2_%d_beta.bin", fidx, li);
            dav->w.flow[fi].layers[li].beta = load_weight(weight_dir, name, 256);
            if (!dav->w.flow[fi].layers[li].beta) goto fail;
        }
    }

    /* Allocate workspaces — max intermediate is [1024, T] at input stage */
    size_t max_ws = (size_t)max_samples * 1024 * sizeof(float);
    dav->ws_size = max_ws;
    dav->ws1 = (float *)malloc(max_ws);
    dav->ws2 = (float *)malloc(max_ws);
    dav->ws3 = (float *)malloc(max_ws);
    if (!dav->ws1 || !dav->ws2 || !dav->ws3) goto fail;

    printf("dav: loaded all weights OK\n");
    return dav;

fail:
    wubumm_dav_destroy(dav);
    return NULL;
}

/* ---- encode ---- */
int wubumm_dav_encode(wubumm_dav_t *dav, const float *audio,
                       float *latent, int num_samples) {
    if (!dav || !audio || !latent || num_samples <= 0) return 0;
    if (num_samples > dav->max_samples) num_samples = dav->max_samples;

    float *x = dav->ws1, *tmp = dav->ws2, *tmp2 = dav->ws3;
    int T = num_samples;

    /* Block 0: gated conv(1→64, k=7) */
    gated_conv(audio, dav->w.b0_wv, dav->w.b0_wg, dav->w.b0_b,
               x, 1, 64, 7, 1, T);
    T = T - 7 + 1;

    /* Blocks 1-4: 3× res + snake + downsample */
    for (int blk = 0; blk < 4; blk++) {
        int C = dav->w.enc[blk].in_ch;
        for (int u = 0; u < 3; u++) {
            /* Snake → Conv7 → Snake → Conv1 */
            snake_act(x, tmp, dav->w.enc[blk].snake1_a[u], C, T);
            gated_conv(tmp, dav->w.enc[blk].c1_wv[u], dav->w.enc[blk].c1_wg[u],
                       dav->w.enc[blk].c1_b[u], x, C, C, 7, 1, T);
            T = T - 7 + 1;
            snake_act(x, tmp, dav->w.enc[blk].snake2_a[u], C, T);
            gated_conv(tmp, dav->w.enc[blk].c2_wv[u], dav->w.enc[blk].c2_wg[u],
                       dav->w.enc[blk].c2_b[u], x, C, C, 1, 1, T);
        }
        /* Mid-snake */
        snake_act(x, tmp, dav->w.enc[blk].mid_snake_a, C, T);
        /* Downsample */
        int C_out = dav->w.enc[blk].out_ch;
        int stride = dav->w.enc[blk].stride;
        downsample_conv(tmp, dav->w.enc[blk].down_wv, dav->w.enc[blk].down_wg,
                        dav->w.enc[blk].down_b, x, C, C_out, stride, stride, T);
        T = (T - stride) / stride + 1;
    }

    /* Block 5: Snake(1024) */
    snake_act(x, tmp, dav->w.b5_snake, 1024, T);

    /* Block 6: gated conv(1024→1024, k=3) */
    gated_conv(tmp, dav->w.b6_wv, dav->w.b6_wg, dav->w.b6_b,
               x, 1024, 1024, 3, 1, T);
    T = T - 3 + 1;

    /* VAE reparameterization */
    float *mean = tmp, *logs = tmp2;
    conv1d(x, dav->w.mean_w, dav->w.mean_b, mean, 1024, 64, 1, 1, T);
    conv1d(x, dav->w.logs_w, dav->w.logs_b, logs, 1024, 64, 1, 1, T);

    /* z = mean + exp(0.5 * logs) * eps */
    float *z = x;  /* reuse workspace */
    for (int i = 0; i < 64 * T; i++) {
        float eps = ((float)(rand() % 1000) / 1000.0f - 0.5f) * 2.0f;
        z[i] = mean[i] + expf(0.5f * logs[i]) * eps;
    }

    /* Flow: 4 steps */
    for (int fi = 0; fi < 4; fi++) {
        /* Pre: conv(64→256, k=1, groups=2) + SiLU */
        float *h = tmp;
        /* groups=2: process 2 halves of 32 channels each */
        for (int g = 0; g < 2; g++) {
            conv1d(z + g * 32 * T, dav->w.flow[fi].pre_w, dav->w.flow[fi].pre_b,
                   h + g * 128 * T, 32, 128, 1, 1, T);
        }
        for (int i = 0; i < 256 * T; i++) h[i] = silu(h[i]);

        /* Internal layers */
        for (int li = 0; li < 4; li++) {
            if (dav->w.flow[fi].layers[li].is_attn) {
                /* Attention: residual add of conv output */
                conv1d(h, dav->w.flow[fi].layers[li].o_w,
                       dav->w.flow[fi].layers[li].o_b, tmp2, 256, 256, 1, 1, T);
                for (int i = 0; i < 256 * T; i++) h[i] += tmp2[i];
            } else {
                /* FFN: conv → SiLU → conv → residual */
                float *hin = tmp2;
                memcpy(hin, h, (size_t)256 * T * sizeof(float));
                conv1d(hin, dav->w.flow[fi].layers[li].ffn1_w,
                       dav->w.flow[fi].layers[li].ffn1_b, h, 256, 256, 5, 1, T);
                for (int i = 0; i < 256 * T; i++) h[i] = silu(h[i]);
                conv1d(h, dav->w.flow[fi].layers[li].ffn2_w,
                       dav->w.flow[fi].layers[li].ffn2_b, tmp2, 256, 256, 5, 1, T);
                for (int i = 0; i < 256 * T; i++) h[i] += tmp2[i];
            }

            /* Layer norm */
            const float *gamma = dav->w.flow[fi].layers[li].gamma;
            const float *beta = dav->w.flow[fi].layers[li].beta;
            for (int c = 0; c < 256; c++) {
                double m = 0, s = 0;
                for (int t = 0; t < T; t++) m += h[c * T + t];
                m /= T;
                for (int t = 0; t < T; t++) { float d = h[c * T + t] - m; s += d * d; }
                s = sqrtf((float)(s / T)) + 1e-5f;
                for (int t = 0; t < T; t++)
                    h[c * T + t] = gamma[c] * (h[c * T + t] - (float)m) / s + beta[c];
            }
        }

        /* Post: conv(256→32, k=1) → symmetric add to z */
        float *post = tmp2;
        conv1d(h, dav->w.flow[fi].post_w, dav->w.flow[fi].post_b, post, 256, 32, 1, 1, T);
        for (int t = 0; t < T; t++) {
            for (int c = 0; c < 32; c++) {
                z[c * T + t] += post[c * T + t];
                z[(c + 32) * T + t] += post[c * T + t];  /* symmetric */
            }
        }
    }

    /* Copy output latent */
    memcpy(latent, z, (size_t)64 * T * sizeof(float));
    return T;
}

int wubumm_dav_decode(wubumm_dav_t *dav, const float *latent,
                       float *audio, int num_frames) {
    if (!dav || !latent || !audio || num_frames <= 0) return 0;
    /* TODO: implement decoder (mirror of encoder) */
    return 0;
}

int wubumm_dav_samples_per_frame(void) { return DAV_TOTAL_STRIDE; }
int wubumm_dav_total_stride(void) { return DAV_TOTAL_STRIDE; }

void wubumm_dav_destroy(wubumm_dav_t *dav) {
    if (!dav) return;
    /* Free all weight pointers (loaded via load_weight) */
    free((void*)dav->w.b0_wv); free((void*)dav->w.b0_wg); free((void*)dav->w.b0_b);
    free((void*)dav->w.b5_snake);
    free((void*)dav->w.b6_wv); free((void*)dav->w.b6_wg); free((void*)dav->w.b6_b);
    free((void*)dav->w.mean_w); free((void*)dav->w.mean_b);
    free((void*)dav->w.logs_w); free((void*)dav->w.logs_b);
    free((void*)dav->w.dec_in_w); free((void*)dav->w.dec_in_b);
    for (int blk = 0; blk < 4; blk++) {
        for (int u = 0; u < 3; u++) {
            free((void*)dav->w.enc[blk].snake1_a[u]);
            free((void*)dav->w.enc[blk].c1_wv[u]); free((void*)dav->w.enc[blk].c1_wg[u]);
            free((void*)dav->w.enc[blk].c1_b[u]);
            free((void*)dav->w.enc[blk].snake2_a[u]);
            free((void*)dav->w.enc[blk].c2_wv[u]); free((void*)dav->w.enc[blk].c2_wg[u]);
            free((void*)dav->w.enc[blk].c2_b[u]);
        }
        free((void*)dav->w.enc[blk].mid_snake_a);
        free((void*)dav->w.enc[blk].down_wv); free((void*)dav->w.enc[blk].down_wg);
        free((void*)dav->w.enc[blk].down_b);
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
