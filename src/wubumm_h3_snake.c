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
int h3_up_full_length(int T, int ratio, int kernel_size) {
    const int pad = kernel_size / ratio - 1;
    const int L = T + 2 * pad;
    return (L - 1) * ratio + kernel_size;      /* conv_transpose1d output length */
}

void h3_upsample(const float *x, float *y, int ch, int T, int ratio, int kernel_size, const float *filt_in) {
    /* Ported 1:1 from MiniMaxH3AudioUpSample1d.forward:
     *   pad = kernel_size//ratio - 1
     *   x   = F.pad(x, (pad, pad), mode="replicate")          <- REPLICATE, not zeros
     *   y   = ratio * conv_transpose1d(x, filter, stride=ratio)
     *   return y[..., pad_left:-pad_right]
     * The convolution output is (T + 2*pad - 1)*ratio + kernel_size long - the old code sized
     * the buffer T*ratio + 2*pad, which TRUNCATED real samples and then cropped past the end. */
    float filt[64];
    if (filt_in) memcpy(filt, filt_in, (size_t)kernel_size * sizeof(float));
    else h3_kaiser_sinc_filter(filt, kernel_size, 0.5f / ratio, 0.6f / ratio);

    const int pad = kernel_size / ratio - 1;
    const int pad_left = pad * ratio + (kernel_size - ratio) / 2;
    const int pad_right = pad * ratio + (kernel_size - ratio + 1) / 2;
    const int L = T + 2 * pad;
    const int full = (L - 1) * ratio + kernel_size;
    const int out_T = full - pad_left - pad_right;      /* == T * ratio */

    memset(y, 0, (size_t)ch * full * sizeof(float));

    for (int c = 0; c < ch; c++) {
        for (int t = 0; t < L; t++) {
            int src = t - pad;                          /* replicate padding */
            if (src < 0) src = 0;
            if (src >= T) src = T - 1;
            const float xv = x[(size_t)c * T + src] * (float)ratio;
            for (int ki = 0; ki < kernel_size; ki++) {
                const int ot = t * ratio + ki;
                if (ot < full) y[(size_t)c * full + ot] += xv * filt[ki];
            }
        }
    }
    for (int c = 0; c < ch; c++)
        memmove(y + (size_t)c * out_T, y + (size_t)c * full + pad_left, (size_t)out_T * sizeof(float));
}

/* ---- Anti-aliased downsample (ratio x) using strided conv with Kaiser-sinc ---- */
void h3_downsample(const float *x, float *y, int ch, int T, int ratio, int kernel_size, const float *filt_in) {
    float filt[64];
    if (filt_in) memcpy(filt, filt_in, (size_t)kernel_size * sizeof(float));
    else h3_kaiser_sinc_filter(filt, kernel_size, 0.5f / ratio, 0.6f / ratio);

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
                              int ratio, int kernel_size,
                              const float *up_filt, const float *down_filt) {
    /* h3_upsample internally computes out_T = T*ratio + 2*pad and then CROPS IN PLACE to
     * exactly T*ratio (see the memmove at its tail). So its output stride is T*ratio, NOT
     * T*ratio + 2*pad - reading the padded length here walked into the neighbouring channel and
     * past the buffer, corrupting the adjacent heap block. Every length below is T*ratio. */
    const int T_up = T * ratio;
    const int dl = kernel_size / 2 - (kernel_size % 2 == 0 ? 1 : 0);
    const int dr = kernel_size / 2;
    const int out_T = (T_up + dl + dr) / ratio;   /* the downsample's natural output length */
    const int full = h3_up_full_length(T, ratio, kernel_size);   /* 2T + 30 for ratio 2, k 12 */
    const int buf_T = (full > T_up ? full : T_up) + 2 * kernel_size;

    float *tmp_up = (float *)malloc((size_t)ch * buf_T * sizeof(float));
    float *tmp_dn = (float *)malloc((size_t)ch * out_T * sizeof(float));
    if (!tmp_up || !tmp_dn) { free(tmp_up); free(tmp_dn); return; }

    h3_upsample(x, tmp_up, ch, T, ratio, kernel_size, up_filt);          /* -> T_up per channel */
    h3_snake_beta_forward(tmp_up, tmp_up, alpha, beta, ch, T_up);   /* in place */
    h3_downsample(tmp_up, tmp_dn, ch, T_up, ratio, kernel_size, down_filt);    /* -> out_T per channel */

    /* An anti-aliased activation is LENGTH-PRESERVING: hand back exactly T per channel. */
    const int n = (out_T < T) ? out_T : T;
    for (int c = 0; c < ch; c++) {
        memcpy(y + (size_t)c * T, tmp_dn + (size_t)c * out_T, (size_t)n * sizeof(float));
        for (int t = n; t < T; t++) y[(size_t)c * T + t] = 0.0f;
    }
    free(tmp_dn);
    free(tmp_up);
}

/* ---- sinc helper ---- */
