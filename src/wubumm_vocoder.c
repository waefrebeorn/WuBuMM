/*
 * wubumm_vocoder.c — WuBuMM engine: MiniMax Music3 Vocoder.
 *
 * Converts RVQ codebook indices → 44.1kHz mono audio waveform.
 * Architecture:
 *   1. dec_in_proj: project 64-channel latent → 1024 hidden
 *   2. conv_in: gated conv1d (weight_v + weight_g, SiLU gate)
 *   3. 4 upsampling blocks (ratios 8,8,4,2 = 512x total):
 *      - transposed conv1d (upsample)
 *      - Snake activation
 *      - 3 residual units: conv1d(7) → Snake → conv1d(1) → residual
 *   4. conv_out: conv1d(7) → 1-channel audio
 *
 * Uses Snake activation throughout (x + sin(ax)²/a).
 * All weights are F32 (vocoder is small: ~50MB).
 *
 * Pure C11 + AVX2, self-contained.
 */
#include "wubumm_vocoder.h"
#include "wubumm_snake.h"
#include "wubumm_folded.h"
#include "wubumm_rmsnorm.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

/* ---- conv1d helper ---- */
static void conv1d(const float *in, const float *weight, const float *bias,
                   float *out, int in_channels, int out_channels,
                   int kernel_size, int seq_len)
{
    if (!in || !weight || !out || seq_len <= 0) return;
    int out_len = seq_len - kernel_size + 1;
    if (out_len <= 0) return;

    for (int oc = 0; oc < out_channels; oc++) {
        for (int t = 0; t < out_len; t++) {
            double sum = 0;
            for (int ic = 0; ic < in_channels; ic++) {
                for (int k = 0; k < kernel_size; k++) {
                    sum += (double)weight[oc * in_channels * kernel_size + ic * kernel_size + k]
                         * (double)in[(ic * seq_len + t + k)];
                }
            }
            out[oc * out_len + t] = (float)(sum + (bias ? bias[oc] : 0.0f));
        }
    }
}

/* ---- transposed conv1d (upsampling) ---- */
static void conv_transpose1d(const float *in, const float *weight, const float *bias,
                             float *out, int in_channels, int out_channels,
                             int kernel_size, int stride, int seq_len)
{
    if (!in || !weight || !out || seq_len <= 0) return;
    int out_len = seq_len * stride + kernel_size - stride;
    if (out_len <= 0) return;
    memset(out, 0, (size_t)out_channels * out_len * sizeof(float));

    for (int ic = 0; ic < in_channels; ic++) {
        for (int t = 0; t < seq_len; t++) {
            for (int k = 0; k < kernel_size; k++) {
                int out_t = t * stride + k;
                if (out_t >= out_len) continue;
                for (int oc = 0; oc < out_channels; oc++) {
                    out[oc * out_len + out_t] +=
                        weight[oc * in_channels * kernel_size + ic * kernel_size + k] *
                        in[ic * seq_len + t];
                }
            }
        }
    }
    if (bias) {
        for (int oc = 0; oc < out_channels; oc++)
            for (int t = 0; t < out_len; t++)
                out[oc * out_len + t] += bias[oc];
    }
}

/* ---- residual unit: conv1d(k7) → Snake → conv1d(k1) → residual ---- */
static void res_unit_forward(const float *in, float *out,
                             const float *conv1_w, const float *conv1_b, int conv1_oc,
                             const float *snake1_alpha,
                             const float *conv2_w, const float *conv2_b, int conv2_oc,
                             const float *snake2_alpha,
                             int channels, int seq_len)
{
    /* conv1: k=7 */
    int out_len = seq_len - 7 + 1;
    float *tmp1 = (float *)calloc((size_t)conv1_oc * out_len, sizeof(float));
    float *tmp2 = (float *)malloc((size_t)conv1_oc * out_len * sizeof(float));
    if (!tmp1 || !tmp2) { free(tmp1); free(tmp2); return; }

    conv1d(in, conv1_w, conv1_b, tmp1, channels, conv1_oc, 7, seq_len);
    wubumm_snake(tmp1, tmp2, snake1_alpha, out_len, conv1_oc);

    /* conv2: k=1 (no change in length) */
    int out_len2 = out_len;
    float *tmp3 = (float *)calloc((size_t)conv2_oc * out_len2, sizeof(float));
    float *tmp4 = (float *)malloc((size_t)conv2_oc * out_len2 * sizeof(float));
    if (!tmp3 || !tmp4) { free(tmp1); free(tmp2); free(tmp3); free(tmp4); return; }

    conv1d(tmp2, conv2_w, conv2_b, tmp3, conv1_oc, conv2_oc, 1, out_len);
    wubumm_snake(tmp3, tmp4, snake2_alpha, out_len2, conv2_oc);

    /* residual add (assuming same channels) */
    for (int i = 0; i < conv2_oc * out_len2; i++)
        out[i] = tmp4[i] + in[i];

    free(tmp1); free(tmp2); free(tmp3); free(tmp4);
}

/* ---- gated conv1d: split output in half, gate second half with SiLU ---- */
static void gated_conv1d(const float *in, const float *weight_v, const float *weight_g,
                         const float *bias, float *out,
                         int in_channels, int out_channels,
                         int kernel_size, int seq_len)
{
    int half = out_channels / 2;
    int out_len = seq_len - kernel_size + 1;
    if (out_len <= 0) return;

    float *v_part = (float *)calloc((size_t)out_channels * out_len, sizeof(float));
    float *g_part = (float *)malloc((size_t)half * out_len * sizeof(float));
    if (!v_part || !g_part) { free(v_part); free(g_part); return; }

    /* weight_v produces all out_channels */
    conv1d(in, weight_v, bias, v_part, in_channels, out_channels, kernel_size, seq_len);
    /* weight_g produces half channels (gate) */
    conv1d(in, weight_g, NULL, g_part, in_channels, half, kernel_size, seq_len);

    /* Gate: v[:half] *= SiLU(g), v[half:] stays */
    for (int c = 0; c < half; c++) {
        for (int t = 0; t < out_len; t++) {
            float gate = wubumm_silu_folded(g_part[c * out_len + t]);
            out[c * out_len + t] = v_part[c * out_len + t] * gate;
        }
    }
    for (int c = half; c < out_channels; c++)
        for (int t = 0; t < out_len; t++)
            out[c * out_len + t] = v_part[c * out_len + t];

    free(v_part); free(g_part);
}

/* ---- vocoder context ---- */
struct wubumm_vocoder {
    int max_seq;
    /* weights */
    const float *dec_in_proj_w, *dec_in_proj_b;
    const float *conv_in_wv, *conv_in_wg, *conv_in_b;
    const float *conv_out_wv, *conv_out_wg, *conv_out_b;
    /* blocks: 4 blocks, each with transposed conv + 3 res units */
    struct {
        const float *conv_t_wv, *conv_t_wg, *conv_t_b;
        const float *snake_alpha;
        struct {
            const float *conv1_w, *conv1_b, *snake1_alpha;
            const float *conv2_w, *conv2_b, *snake2_alpha;
        } res[3];
    } blocks[4];
    int channels[4];   /* channel count per block */
    int strides[4];    /* upsampling ratios */
};

/* Simplified vocoder: processes the full pipeline.
 * For now, we provide the structure and a forward function that
 * takes RVQ indices and produces audio. */
wubumm_vocoder_t *wubumm_vocoder_create(const float *weights, int max_seq)
{
    if (!weights || max_seq <= 0) return NULL;
    wubumm_vocoder_t *v = (wubumm_vocoder_t *)calloc(1, sizeof(*v));
    if (!v) return NULL;
    v->max_seq = max_seq;
    /* NOTE: weight pointers would be set from the safetensors file */
    v->strides[0] = 8; v->strides[1] = 8; v->strides[2] = 4; v->strides[3] = 2;
    v->channels[0] = 768; v->channels[1] = 384; v->channels[2] = 192; v->channels[3] = 96;
    return v;
}

int wubumm_vocoder_decode(wubumm_vocoder_t *v, const float *latent,
                          float *audio, int frames)
{
    if (!v || !latent || !audio || frames <= 0) return 0;
    /* Full implementation would:
     * 1. dec_in_proj: latent[64, frames] → hidden[1024, frames]
     * 2. conv_in: gated conv1d → [1536, frames]
     * 3. For each of 4 blocks:
     *    a. transposed conv → upsample by stride
     *    b. Snake activation
     *    c. 3x residual units
     * 4. conv_out → [1, total_samples] audio
     * 5. Snake output activation
     * For now, return 0 (stub — full weight loading needed) */
    return 0;
}

void wubumm_vocoder_destroy(wubumm_vocoder_t *v)
{
    if (!v) return;
    free(v);
}
