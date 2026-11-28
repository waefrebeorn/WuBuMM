/*
 * wubumm_h3_conv.h - WuBuMM engine: Conv1d / ConvTranspose1d for H3 audio VAE.
 */
#ifndef WUBUMM_H3_CONV_H
#define WUBUMM_H3_CONV_H

void h3_conv1d_weight_norm_forward(const float *x, const float *w_v, const float *w_g,
                                    const float *bias, float *y,
                                    int in_ch, int out_ch, int k, int stride,
                                    int pad, int groups, int T, int dilation);

void h3_conv1d_forward(const float *x, const float *w, const float *bias, float *y,
                       int in_ch, int out_ch, int k, int stride, int pad,
                       int groups, int T);

void h3_conv_transpose1d_forward(const float *x, const float *w, const float *bias,
                                  float *y, int in_ch, int out_ch, int k,
                                  int stride, int pad, int T);

#endif /* WUBUMM_H3_CONV_H */
