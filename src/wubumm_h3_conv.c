/*
 * wubumm_h3_conv.c - WuBuMM engine: Conv1d / ConvTranspose1d for H3 audio VAE.
 * C11. Weight-normalized convolutions.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---- Weight-normalized Conv1d forward ---- */
/* weight: [out_ch, in_ch, k], stored as [out_ch, in_ch/groups, k] for depthwise */
/* For weight-norm: weight = weight_v * weight_g / norm(weight_v) */
void h3_conv1d_weight_norm_forward(const float *x, const float *w_v, const float *w_g,
                                    const float *bias, float *y,
                                    int in_ch, int out_ch, int k, int stride,
                                    int pad, int groups, int T, int dilation) {
    /* DILATION WAS NEVER APPLIED. The caller computed it, used it only to size the padding and
     * then dropped it, so the three "dilated" paths in an AMP block were three identical convs
     * with different padding - and for dilation>1 the padding made out_T exceed T, writing past
     * the C*T buffers. That produced both the garbage and the segfault. */
    const int keff = dilation * (k - 1) + 1;   /* kernel span with dilation */
    int out_T = (T + 2 * pad - keff) / stride + 1;
    int oc_per_group = out_ch / groups;
    int ic_per_group = in_ch / groups;

    memset(y, 0, (size_t)out_ch * out_T * sizeof(float));

    for (int oc = 0; oc < out_ch; oc++) {
        int g = oc / oc_per_group;
        /* Compute weight norm scale for this output channel */
        float norm_sq = 0;
        for (int ic = 0; ic < ic_per_group; ic++)
            for (int ki = 0; ki < k; ki++)
                norm_sq += w_v[oc * ic_per_group * k + ic * k + ki] *
                           w_v[oc * ic_per_group * k + ic * k + ki];
        float scale = w_g[oc] / sqrtf(norm_sq + 1e-12f);

        for (int t = 0; t < out_T; t++) {
            float sum = bias ? bias[oc] : 0.0f;
            for (int ic = 0; ic < ic_per_group; ic++) {
                int ic_global = g * ic_per_group + ic;
                for (int ki = 0; ki < k; ki++) {
                    int xt = t * stride + ki * dilation - pad;
                    if (xt >= 0 && xt < T) {
                        sum += scale * w_v[oc * ic_per_group * k + ic * k + ki] *
                               x[ic_global * T + xt];
                    }
                }
            }
            y[oc * out_T + t] = sum;
        }
    }
}

/* ---- Standard Conv1d forward (no weight norm) ---- */
void h3_conv1d_forward(const float *x, const float *w, const float *bias, float *y,
                       int in_ch, int out_ch, int k, int stride, int pad,
                       int groups, int T) {
    int out_T = (T + 2 * pad - k) / stride + 1;
    int oc_per_group = out_ch / groups;
    int ic_per_group = in_ch / groups;

    memset(y, 0, (size_t)out_ch * out_T * sizeof(float));

    for (int oc = 0; oc < out_ch; oc++) {
        int g = oc / oc_per_group;
        for (int t = 0; t < out_T; t++) {
            float sum = bias ? bias[oc] : 0.0f;
            for (int ic = 0; ic < ic_per_group; ic++) {
                int ic_global = g * ic_per_group + ic;
                for (int ki = 0; ki < k; ki++) {
                    int xt = t * stride + ki - pad;
                    if (xt >= 0 && xt < T) {
                        sum += w[(oc * ic_per_group + ic) * k + ki] *
                               x[ic_global * T + xt];
                    }
                }
            }
            y[oc * out_T + t] = sum;
        }
    }
}

/* ---- ConvTranspose1d forward ---- */
void h3_conv_transpose1d_forward(const float *x, const float *w, const float *bias,
                                  float *y, int in_ch, int out_ch, int k,
                                  int stride, int pad, int T) {
    /* PyTorch ConvTranspose1d output length = (T-1)*stride - 2*pad + k. The old code dropped
     * the -2*pad term, so for stage 0 it produced 214 samples per channel while every consumer
     * downstream read them at stride 210 - matching rms, uncorrelated content (cos 0.0145). */
    int out_T = (T - 1) * stride - 2 * pad + k;
    memset(y, 0, (size_t)out_ch * out_T * sizeof(float));

    for (int ic = 0; ic < in_ch; ic++) {
        for (int t = 0; t < T; t++) {
            for (int ki = 0; ki < k; ki++) {
                int out_t = t * stride + ki - pad;
                if (out_t >= 0 && out_t < out_T) {
                    for (int oc = 0; oc < out_ch; oc++) {
                        y[oc * out_T + out_t] += w[ic * out_ch * k + oc * k + ki] *
                                                    x[ic * T + t];
                    }
                }
            }
        }
    }
    if (bias) {
        for (int oc = 0; oc < out_ch; oc++)
            for (int t = 0; t < out_T; t++)
                y[oc * out_T + t] += bias[oc];
    }
}
