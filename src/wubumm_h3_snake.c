/*
 * wubumm_h3_snake.c - WuBuMM engine: Snake / SnakeBeta activations for H3 audio VAE.
 * C11. Anti-aliased resampling (Kaiser-sinc) for alias-free BigVGAN activations.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---- Snake1d: x + (alpha + 1e-9)^-1 * sin(alpha*x)^2 ---- */
void h3_snake_forward(const float *x, float *y, const float *alpha,
                      int ch, int T) {
    for (int c = 0; c < ch; c++) {
        float a = alpha[c];
        float inv_a = 1.0f / (a + 1e-9f);
        for (int t = 0; t < T; t++) {
            float xv = x[c * T + t];
            float s = sinf(a * xv);
            y[c * T + t] = xv + inv_a * s * s;
        }
    }
}

/* ---- SnakeBeta: x + (exp(beta) + 1e-9)^-1 * sin(exp(alpha)*x)^2 ---- */
void h3_snake_beta_forward(const float *x, float *y,
                           const float *alpha, const float *beta,
                           int ch, int T) {
    for (int c = 0; c < ch; c++) {
        float a = expf(alpha[c]);
        float inv_b = 1.0f / (expf(beta[c]) + 1e-9f);
        for (int t = 0; t < T; t++) {
            float xv = x[c * T + t];
            float s = sinf(a * xv);
            y[c * T + t] = xv + inv_b * s * s;
        }
    }
}

/* ---- sinc helper ---- */
static float sincf(float x) {
    if (fabsf(x) < 1e-8f) return 1.0f;
    return sinf((float)M_PI * x) / ((float)M_PI * x);
}

/* ---- Kaiser-sinc low-pass filter coefficients ---- */
/* Returns a filter of length kernel_size, stored in out[0..kernel_size-1] */
void h3_kaiser_sinc_filter(float *out, int kernel_size, float cutoff, float half_width) {
    int half_size = kernel_size / 2;
    float beta;
    float attenuation = 2.285f * (half_size - 1) * (float)M_PI * (4.0f * half_width) + 7.95f;
    if (attenuation > 50.0f)
        beta = 0.1102f * (attenuation - 8.7f);
    else if (attenuation >= 21.0f)
        beta = 0.5842f * powf(attenuation - 21.0f, 0.4f) + 0.07886f * (attenuation - 21.0f);
    else
        beta = 0.0f;

    /* Kaiser window */
    float wsum = 0;
    for (int i = 0; i < kernel_size; i++) {
        float n = (float)(i - half_size);
        float arg = beta * sqrtf(1.0f - (2.0f * n / (kernel_size - 1)) * (2.0f * n / (kernel_size - 1)));
        /* Simplified: use the standard Kaiser formula */
        float ratio = 2.0f * (float)i / (kernel_size - 1) - 1.0f;
        arg = beta * sqrtf(fmaxf(0.0f, 1.0f - ratio * ratio));
        /* Bessel I0 approximation */
        float i0 = 1.0f, term = 1.0f;
        for (int k = 1; k <= 20; k++) {
            term *= (arg / (2.0f * k)) * (arg / (2.0f * k));
            i0 += term;
        }
        /* Normalize: divide by I0(beta) */
        float i0_beta = 1.0f, term_beta = 1.0f;
        for (int k = 1; k <= 20; k++) {
            term_beta *= (beta / (2.0f * k)) * (beta / (2.0f * k));
            i0_beta += term_beta;
        }
        out[i] = i0 / i0_beta;
        wsum += out[i];
    }
    for (int i = 0; i < kernel_size; i++) out[i] /= wsum;

    /* Apply sinc */
    float sinc_sum = 0;
    for (int i = 0; i < kernel_size; i++) {
        float n = (float)(i - half_size) + (kernel_size % 2 == 0 ? 0.5f : 0.0f);
        out[i] *= 2.0f * cutoff * sincf(2.0f * cutoff * n);
        sinc_sum += out[i];
    }
    /* Normalize to sum 1 */
    for (int i = 0; i < kernel_size; i++) out[i] /= sinc_sum;
}

/* ---- Anti-aliased upsample (ratio x) using transposed conv with Kaiser-sinc ---- */
void h3_upsample(const float *x, float *y, int ch, int T, int ratio, int kernel_size) {
    /* Compute filter */
    float filt[64]; /* max kernel size */
    h3_kaiser_sinc_filter(filt, kernel_size, 0.5f / ratio, 0.6f / ratio);

    int pad = kernel_size / ratio - 1;
    int pad_left = pad * ratio + (kernel_size - ratio) / 2;
    int pad_right = pad * ratio + (kernel_size - ratio + 1) / 2;
    int out_T = T * ratio + 2 * pad;

    memset(y, 0, (size_t)ch * out_T * sizeof(float));

    for (int c = 0; c < ch; c++) {
        /* Pad input */
        float *xp = (float *)calloc((size_t)T + 2 * pad, sizeof(float));
        memcpy(xp + pad, x + c * T, T * sizeof(float));

        /* Transposed conv (stride=ratio) */
        for (int t = 0; t < T + 2 * pad; t++) {
            for (int ki = 0; ki < kernel_size; ki++) {
                int out_t = t * ratio + ki;
                if (out_t < out_T) {
                    y[c * out_T + out_t] += ratio * xp[t] * filt[ki];
                }
            }
        }
        free(xp);
    }

    /* Crop to remove padding: output length = T * ratio */
    int final_T = T * ratio;
    for (int c = 0; c < ch; c++) {
        memmove(y + c * final_T, y + c * out_T + pad_left, final_T * sizeof(float));
    }
}

/* ---- Anti-aliased downsample (ratio x) using strided conv with Kaiser-sinc ---- */
void h3_downsample(const float *x, float *y, int ch, int T, int ratio, int kernel_size) {
    float filt[64];
    h3_kaiser_sinc_filter(filt, kernel_size, 0.5f / ratio, 0.6f / ratio);

    int pad_left = kernel_size / 2 - (kernel_size % 2 == 0 ? 1 : 0);
    int pad_right = kernel_size / 2;
    int padded_T = T + pad_left + pad_right;
    int out_T = padded_T / ratio;

    for (int c = 0; c < ch; c++) {
        /* Pad with replication */
        float *xp = (float *)calloc((size_t)padded_T, sizeof(float));
        for (int t = 0; t < padded_T; t++) {
            int src = t - pad_left;
            if (src < 0) src = 0;
            if (src >= T) src = T - 1;
            xp[t] = x[c * T + src];
        }
        /* Strided conv (depthwise) */
        for (int t = 0; t < out_T; t++) {
            float sum = 0;
            for (int ki = 0; ki < kernel_size; ki++) {
                sum += xp[t * ratio + ki] * filt[ki];
            }
            y[c * out_T + t] = sum;
        }
        free(xp);
    }
}

/* ---- anti-aliased activation: upsample -> activate -> downsample ---- */
void h3_alias_free_activation(const float *x, float *y, int ch, int T,
                              const float *alpha, const float *beta,
                              int ratio, int kernel_size) {
    /* h3_upsample writes T*ratio + 2*pad samples (pad = kernel_size/ratio - 1), NOT T*ratio.
     * Allocating only T*ratio overflowed the heap by 2*pad*ch floats per call - that was the
     * segfault in the audio decoder's first AMP block. Size both scratch buffers for the
     * padded length and hand that same length to the activation and the downsample. */
    const int pad = kernel_size / ratio - 1;
    const int T_pad = T * ratio + 2 * pad;
    float *tmp_up = (float *)malloc((size_t)ch * T_pad * sizeof(float));
    float *tmp_act = (float *)malloc((size_t)ch * T_pad * sizeof(float));
    if (!tmp_up || !tmp_act) { free(tmp_up); free(tmp_act); return; }

    h3_upsample(x, tmp_up, ch, T, ratio, kernel_size);
    h3_snake_beta_forward(tmp_up, tmp_act, alpha, beta, ch, T_pad);

    /* The up/down pair does NOT round-trip to T: the downsample returns
     * (T_pad + pad_left + pad_right)/ratio, which is T + 10 for ratio 2 / kernel 12. Writing that
     * straight out made the per-channel stride T+10 while every caller indexes it as T, and the
     * AMP block then read far past the valid data (uninitialised -> 1e35). Crop to exactly T so
     * the activation is length-preserving, which is what an anti-aliased activation must be. */
    const int dl = kernel_size / 2 - (kernel_size % 2 == 0 ? 1 : 0);
    const int dr = kernel_size / 2;
    const int out_T = (T_pad + dl + dr) / ratio;
    if (out_T == T) {
        h3_downsample(tmp_act, y, ch, T_pad, ratio, kernel_size);
    } else {
        float *tmp_dn = (float *)malloc((size_t)ch * out_T * sizeof(float));
        if (!tmp_dn) { free(tmp_up); free(tmp_act); return; }
        h3_downsample(tmp_act, tmp_dn, ch, T_pad, ratio, kernel_size);
        const int n = (out_T < T) ? out_T : T;
        for (int c = 0; c < ch; c++) {
            memcpy(y + (size_t)c * T, tmp_dn + (size_t)c * out_T, (size_t)n * sizeof(float));
            for (int t = n; t < T; t++) y[(size_t)c * T + t] = 0.0f;   /* pad if short */
        }
        free(tmp_dn);
    }

    free(tmp_up);
    free(tmp_act);
}

/* ---- sinc helper ---- */
