/* c_h3conv_test.c — test H3 conv1d/convT1d + snake + weight norm in isolation.
 * Verify against scalar reference, then against engine.
 */
#include "wubumm_h3_conv.h"
#include "wubumm_h3_snake.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static void fill_rand(float *buf, long n, unsigned seed) {
    for (long i = 0; i < n; i++) {
        seed = seed * 1103515245u + 12345u;
        buf[i] = ((float)(seed & 0x7fffffff) / (float)0x7fffffff) * 2.0f - 1.0f;
    }
}

/* Scalar reference: conv1d (no weight norm) */
static void conv1d_ref(const float *x, const float *w, const float *bias,
                       float *y, int in_ch, int out_ch, int k, int stride, int pad, int T) {
    int out_T = (T + 2*pad - k) / stride + 1;
    for (int oc = 0; oc < out_ch; oc++) {
        for (int t = 0; t < out_T; t++) {
            double sum = bias ? (double)bias[oc] : 0.0;
            for (int ic = 0; ic < in_ch; ic++) {
                for (int ki = 0; ki < k; ki++) {
                    int xt = t*stride + ki - pad;
                    if (xt >= 0 && xt < T)
                        sum += (double)w[(oc*in_ch+ic)*k+ki] * (double)x[ic*T+xt];
                }
            }
            y[oc*out_T+t] = (float)sum;
        }
    }
}

/* Scalar reference: conv1d with weight norm */
static void conv1d_wn_ref(const float *x, const float *w_v, const float *w_g, const float *bias,
                           float *y, int in_ch, int out_ch, int k, int stride, int pad, int T) {
    int out_T = (T + 2*pad - k) / stride + 1;
    for (int oc = 0; oc < out_ch; oc++) {
        /* compute weight norm scale */
        double norm_sq = 0;
        for (int ic = 0; ic < in_ch; ic++)
            for (int ki = 0; ki < k; ki++)
                norm_sq += (double)w_v[oc*in_ch*k+ic*k+ki] * (double)w_v[oc*in_ch*k+ic*k+ki];
        float scale = w_g[oc] / sqrtf(norm_sq + 1e-12f);
        for (int t = 0; t < out_T; t++) {
            double sum = bias ? (double)bias[oc] : 0.0;
            for (int ic = 0; ic < in_ch; ic++) {
                for (int ki = 0; ki < k; ki++) {
                    int xt = t*stride + ki - pad;
                    if (xt >= 0 && xt < T)
                        sum += scale * (double)w_v[oc*in_ch*k+ic*k+ki] * (double)x[ic*T+xt];
                }
            }
            y[oc*out_T+t] = (float)sum;
        }
    }
}

/* Scalar reference: conv_transpose1d */
static void convT1d_ref(const float *x, const float *w, const float *bias,
                        float *y, int in_ch, int out_ch, int k, int stride, int T) {
    int out_T = T * stride + k - stride;
    memset(y, 0, (size_t)out_ch * out_T * sizeof(float));
    for (int ic = 0; ic < in_ch; ic++)
        for (int t = 0; t < T; t++)
            for (int ki = 0; ki < k; ki++) {
                int out_t = t*stride + ki;
                if (out_t < out_T)
                    for (int oc = 0; oc < out_ch; oc++)
                        y[oc*out_T+out_t] += (double)w[ic*out_ch*k+oc*k+ki] * (double)x[ic*T+t];
            }
    if (bias)
        for (int oc = 0; oc < out_ch; oc++)
            for (int t = 0; t < out_T; t++)
                y[oc*out_T+t] += (double)bias[oc];
}

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    int pass = 1;

    /* ---- Test 1: conv1d (no weight norm) ---- */
    {
        int in_ch=4, out_ch=8, k=3, stride=1, pad=1, T=16;
        int out_T = (T + 2*pad - k) / stride + 1;
        float x[16*4], w[8*4*3], b[8], y[8*out_T], y_ref[8*out_T];
        fill_rand(x, in_ch*T, 1);
        fill_rand(w, out_ch*in_ch*k, 2);
        fill_rand(b, out_ch, 3);
        h3_conv1d_forward(x, w, b, y, in_ch, out_ch, k, stride, pad, 1, T);
        conv1d_ref(x, w, b, y_ref, in_ch, out_ch, k, stride, pad, T);
        double md = 0;
        for (int i = 0; i < out_ch*out_T; i++) {
            double d = fabs((double)y[i] - (double)y_ref[i]);
            if (d > md) md = d;
        }
        printf("[%s] conv1d: maxdiff=%.6e %s\n", md < 1e-5 ? "PASS" : "FAIL", md, md < 1e-5 ? "" : "MISMATCH");
        if (md >= 1e-5) pass = 0;
    }

    /* ---- Test 2: conv1d with weight norm ---- */
    {
        int in_ch=4, out_ch=8, k=3, stride=1, pad=1, T=16;
        int out_T = (T + 2*pad - k) / stride + 1;
        float x[16*4], w_v[8*4*3], w_g[8], b[8], y[8*out_T], y_ref[8*out_T];
        fill_rand(x, in_ch*T, 10);
        fill_rand(w_v, out_ch*in_ch*k, 20);
        fill_rand(w_g, out_ch, 30);
        fill_rand(b, out_ch, 40);
        h3_conv1d_weight_norm_forward(x, w_v, w_g, b, y, in_ch, out_ch, k, stride, pad, 1, T, 1);
        conv1d_wn_ref(x, w_v, w_g, b, y_ref, in_ch, out_ch, k, stride, pad, T);
        double md = 0;
        for (int i = 0; i < out_ch*out_T; i++) {
            double d = fabs((double)y[i] - (double)y_ref[i]);
            if (d > md) md = d;
        }
        printf("[%s] conv1d_wn: maxdiff=%.6e %s\n", md < 1e-5 ? "PASS" : "FAIL", md, md < 1e-5 ? "" : "MISMATCH");
        if (md >= 1e-5) pass = 0;
    }

    /* ---- Test 3: conv_transpose1d ---- */
    {
        int in_ch=4, out_ch=8, k=4, stride=2, T=8;
        int out_T = T * stride + k - stride;
        float x[8*4], w[4*8*4], b[8], y[8*out_T], y_ref[8*out_T];
        fill_rand(x, in_ch*T, 100);
        fill_rand(w, in_ch*out_ch*k, 200);
        fill_rand(b, out_ch, 300);
        h3_conv_transpose1d_forward(x, w, b, y, in_ch, out_ch, k, stride, 0, T);
        convT1d_ref(x, w, b, y_ref, in_ch, out_ch, k, stride, T);
        double md = 0;
        for (int i = 0; i < out_ch*out_T; i++) {
            double d = fabs((double)y[i] - (double)y_ref[i]);
            if (d > md) md = d;
        }
        printf("[%s] convT1d: maxdiff=%.6e %s\n", md < 1e-5 ? "PASS" : "FAIL", md, md < 1e-5 ? "" : "MISMATCH");
        if (md >= 1e-5) pass = 0;
    }

    /* ---- Test 4: snake activation ---- */
    {
        int ch=4, T=16;
        float x[16*4], y[16*4], y_ref[16*4], alpha[4];
        fill_rand(x, ch*T, 1000);
        fill_rand(alpha, ch, 2000);
        h3_snake_forward(x, y, alpha, ch, T);
        for (int c = 0; c < ch; c++) {
            float a = alpha[c], inv_a = 1.0f / (a + 1e-9f);
            for (int t = 0; t < T; t++) {
                float xv = x[c*T+t];
                y_ref[c*T+t] = xv + inv_a * sinf(a * xv) * sinf(a * xv);
            }
        }
        double md = 0;
        for (int i = 0; i < ch*T; i++) {
            double d = fabs((double)y[i] - (double)y_ref[i]);
            if (d > md) md = d;
        }
        printf("[%s] snake: maxdiff=%.6e %s\n", md < 1e-5 ? "PASS" : "FAIL", md, md < 1e-5 ? "" : "MISMATCH");
        if (md >= 1e-5) pass = 0;
    }

    /* ---- Test 5: snake_beta ---- */
    {
        int ch=4, T=16;
        float x[16*4], y[16*4], y_ref[16*4], alpha[4], beta[4];
        fill_rand(x, ch*T, 10000);
        fill_rand(alpha, ch, 20000);
        fill_rand(beta, ch, 30000);
        h3_snake_beta_forward(x, y, alpha, beta, ch, T);
        for (int c = 0; c < ch; c++) {
            float a = expf(alpha[c]), inv_b = 1.0f / (expf(beta[c]) + 1e-9f);
            for (int t = 0; t < T; t++) {
                float xv = x[c*T+t];
                y_ref[c*T+t] = xv + inv_b * sinf(a * xv) * sinf(a * xv);
            }
        }
        double md = 0;
        for (int i = 0; i < ch*T; i++) {
            double d = fabs((double)y[i] - (double)y_ref[i]);
            if (d > md) md = d;
        }
        printf("[%s] snake_beta: maxdiff=%.6e %s\n", md < 1e-5 ? "PASS" : "FAIL", md, md < 1e-5 ? "" : "MISMATCH");
        if (md >= 1e-5) pass = 0;
    }

    printf("\n%s\n", pass ? "ALL CONV/SNAKE TESTS PASS" : "SOME TESTS FAILED");
    return pass ? 0 : 1;
}
