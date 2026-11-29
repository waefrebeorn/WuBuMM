/*
 * wubumm_kokoro_gen2.c - WuBuMM engine: Kokoro iSTFTNet generator, C11.
 *
 * Generator.forward, transcribed from kokoro/istftnet.py:
 *   for i in upsamples:
 *       x = leaky_relu(x, 0.1)
 *       x_source = noise_res[i](noise_conv[i](har), s)
 *       x = ups[i](x);  if last: x = reflection_pad(x)
 *       x = x + x_source
 *       x = mean over 3 AdaINResBlock1(x, s)
 *   x = leaky_relu(x, 0.01); x = conv_post(x)
 *   spec = exp(x[:11]); phase = sin(x[11:22]); audio = istft(spec, phase)
 *
 * AdaINResBlock1 uses Snake1D:  x + (1/alpha)*sin(alpha*x)^2, with per-channel learned alpha.
 * Every conv is weight-NORMALISED, including the ConvTranspose1d upsamplers.
 *
 * The reference path is verified starting from the REFERENCE har, so this module is measured on its
 * own arithmetic rather than on the upstream f0/sin boundary (see L309).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubumm_kokoro.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void dbg2(const char *tag, const float *v, int C, int T) {
    const char *dir = getenv("KOKORO_DEBUG");
    if (!dir || !*dir) return;
    char path[512];
    snprintf(path, sizeof(path), "%s/c_%s.bin", dir, tag);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    int hdr[2] = {C, T};
    fwrite(hdr, 4, 2, f);
    fwrite(v, sizeof(float), (size_t)C * T, f);
    fclose(f);
}

static void wn2(const float *v, const float *g, int O, int per, float *w) {
    for (int o = 0; o < O; o++) {
        const float *vo = v + (size_t)o * per;
        float *wo = w + (size_t)o * per;
        double sq = 0.0;
        for (int i = 0; i < per; i++) sq += (double)vo[i] * vo[i];
        const float inv = (sq > 0.0) ? (float)(1.0 / sqrt(sq)) : 0.0f;
        for (int i = 0; i < per; i++) wo[i] = vo[i] * inv * g[o];
    }
}

/* stride-1 conv with dilation: pad = dilation*(K-1)/2 */
static void convd(const float *x, int C, int T, const float *w, const float *b,
                  int O, int K, int dil, float *out) {
    const int pad = dil * (K - 1) / 2;
    for (int o = 0; o < O; o++) {
        float *yo = out + (size_t)o * T;
        const float bv = b ? b[o] : 0.0f;
        for (int t = 0; t < T; t++) yo[t] = bv;
        for (int i = 0; i < C; i++) {
            const float *wr = w + ((size_t)o * C + i) * K;
            const float *xi = x + (size_t)i * T;
            for (int k = 0; k < K; k++) {
                const float wv = wr[k];
                if (wv == 0.0f) continue;
                const int shift = dil * k - pad;
                const int t0 = (-shift > 0) ? -shift : 0;
                const int t1 = (T - shift < T) ? (T - shift) : T;
                for (int t = t0; t < t1; t++) yo[t] += wv * xi[t + shift];
            }
        }
    }
}

/* general ConvTranspose1d, groups=1: Tout = (T-1)*stride - 2*pad + K */
static void convt(const float *x, int C, int T, const float *w, const float *b,
                  int O, int K, int stride, int pad, int Tout, float *out) {
    for (int o = 0; o < O; o++) {
        float *yo = out + (size_t)o * Tout;
        const float bv = b ? b[o] : 0.0f;
        for (int t = 0; t < Tout; t++) yo[t] = bv;
        for (int i = 0; i < C; i++) {
            /* plain Conv1d weights are [out, in, K]: (o*C + i)*K.
             * Do NOT copy the ConvTranspose indexing here - a blind string replace once applied
             * the transposed layout to this function and silently broke the noise branch. */
            const float *wr = w + ((size_t)i * O + o) * K;   /* ConvTranspose1d: [in, out, K] */
            const float *xi = x + (size_t)i * T;
            for (int t = 0; t < T; t++) {
                const float xv = xi[t];
                const int base = t * stride - pad;
                for (int k = 0; k < K; k++) {
                    const int j = base + k;
                    if (j >= 0 && j < Tout) yo[j] += xv * wr[k];
                }
            }
        }
    }
}

static void inst_norm2(float *x, int C, int T) {
    for (int c = 0; c < C; c++) {
        float *xc = x + (size_t)c * T;
        double mean = 0.0;
        for (int t = 0; t < T; t++) mean += xc[t];
        mean /= (double)T;
        double var = 0.0;
        for (int t = 0; t < T; t++) { const double d = xc[t] - mean; var += d * d; }
        var /= (double)T;
        const float inv = (float)(1.0 / sqrt(var + 1e-5));
        for (int t = 0; t < T; t++) xc[t] = (float)((xc[t] - mean) * inv);
    }
}

static void adain2(float *x, int C, int T, const float *style, const float *fc_w, const float *fc_b,
                   float *gb) {
    for (int r = 0; r < 2 * C; r++) {
        const float *wr = fc_w + (size_t)r * KOKORO_STYLE_DIM;
        float acc = fc_b ? fc_b[r] : 0.0f;
        for (int k = 0; k < KOKORO_STYLE_DIM; k++) acc += wr[k] * style[k];
        gb[r] = acc;
    }
    inst_norm2(x, C, T);
    for (int c = 0; c < C; c++) {
        const float g = 1.0f + gb[c], bb = gb[C + c];
        float *xc = x + (size_t)c * T;
        for (int t = 0; t < T; t++) xc[t] = g * xc[t] + bb;
    }
}

/* Snake1D: x + (1/alpha) * sin(alpha*x)^2, per channel */
static void snake(float *x, int C, int T, const float *alpha) {
    for (int c = 0; c < C; c++) {
        const float a = alpha[c];
        const float inv = a != 0.0f ? 1.0f / a : 0.0f;
        float *xc = x + (size_t)c * T;
        for (int t = 0; t < T; t++) {
            const float s = sinf(a * xc[t]);
            xc[t] += inv * s * s;
        }
    }
}

static void leaky2(float *x, size_t n, float slope) {
    for (size_t i = 0; i < n; i++) if (x[i] < 0.0f) x[i] *= slope;
}

/* AdaINResBlock1.forward: three (conv,conv) pairs each surrounded by AdaIN+Snake, residual add. */
void kokoro_resblock(const kokoro_resblk_t *r, const float *xin, int T, const float *style,
                     float *out, float *scratch) {
    const int C = r->c;
    const int kper = C * C * 11;                 /* largest kernel (k=11) */
    float *wbuf = scratch;
    float *cur = wbuf + (size_t)kper;
    float *t1 = cur + (size_t)C * T;
    float *t2 = t1 + (size_t)C * T;
    float *gb = t2 + (size_t)C * T;

    memcpy(cur, xin, (size_t)C * T * sizeof(float));
    if (getenv("KOKORO_GEN_DEBUG")) printf("[rb] c=%d T=%d k=%d,%d,%d\n", C, T, r->k[0], r->k[1], r->k[2]);
    for (int j = 0; j < 3; j++) {
        if (getenv("KOKORO_GEN_DEBUG")) printf("[rb]   j=%d k=%d dil=%d\n", j, r->k[j], r->dil[j]);
        /* t1 = convs1[j]( snake( adain1[j](cur) ) ) */
        memcpy(t2, cur, (size_t)C * T * sizeof(float));
        adain2(t2, C, T, style, r->n1_fc_w[j], r->n1_fc_b[j], gb);
        snake(t2, C, T, r->alpha1[j]);
        if (getenv("KOKORO_GEN_DEBUG")) printf("[rb]     adain1+snake ok\n");
        if (getenv("KOKORO_GEN_DEBUG"))
            printf("[rb]     wn: v=%p g=%p b=%p per=%d O=%d\n", (const void *)r->c1_v[j],
                   (const void *)r->c1_g[j], (const void *)r->c1_b[j], C * r->k[j], C);
        wn2(r->c1_v[j], r->c1_g[j], C, C * r->k[j], wbuf);
        if (getenv("KOKORO_GEN_DEBUG")) printf("[rb]     wn ok\n");
        convd(t2, C, T, wbuf, r->c1_b[j], C, r->k[j], r->dil[j], t1);
        if (getenv("KOKORO_GEN_DEBUG")) printf("[rb]     conv1 ok\n");

        adain2(t1, C, T, style, r->n2_fc_w[j], r->n2_fc_b[j], gb);
        snake(t1, C, T, r->alpha2[j]);
        if (getenv("KOKORO_GEN_DEBUG")) printf("[rb]     adain2+snake ok\n");
        wn2(r->c2_v[j], r->c2_g[j], C, C * r->k[j], wbuf);
        convd(t1, C, T, wbuf, r->c2_b[j], C, r->k[j], 1, t2);   /* convs2 always dilation 1 */
        if (getenv("KOKORO_GEN_DEBUG")) printf("[rb]     conv2 ok\n");

        for (size_t i = 0; i < (size_t)C * T; i++) cur[i] += t2[i];
    }
    memcpy(out, cur, (size_t)C * T * sizeof(float));
}

/* reflect pad (1,0): prepend the second sample */
static void reflect_pad1(const float *x, int C, int T, float *out) {
    for (int c = 0; c < C; c++) {
        out[(size_t)c * (T + 1)] = x[(size_t)c * T + 1];
        memcpy(out + (size_t)c * (T + 1) + 1, x + (size_t)c * T, (size_t)T * sizeof(float));
    }
}

/* iSTFT matching torch.istft(center=True, hann periodic, hop=5, n_fft=20) -> (nframes-1)*hop */
int kokoro_istft(const float *spec, const float *phase, int bins, int nf, float *out) {
    const int nfft = KOKORO_NFFT;
    const int hop = KOKORO_HOP;
    const int pad = nfft / 2;
    const int len = (nf - 1) * hop;
    float *acc = (float *)calloc((size_t)(len + 2 * pad), sizeof(float));
    float *wsum = (float *)calloc((size_t)(len + 2 * pad), sizeof(float));
    float w[32];
    for (int i = 0; i < nfft; i++) w[i] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * i / nfft));

    for (int f = 0; f < nf; f++) {
        const int start = f * hop;
        for (int n = 0; n < nfft; n++) {
            /* irfft of the 11 bins; bin 0 and Nyquist are not doubled */
            /* `spec` is a MAGNITUDE and `phase` a phase ANGLE. torch.istft recombines them as
             * re = mag*cos(ph), im = mag*sin(ph) before the inverse transform. Using the
             * magnitude directly as the real part (with sin() as the imaginary part) is wrong. */
            double v = spec[0 * nf + f] * cos(phase[0 * nf + f]);
            for (int k = 1; k < bins - 1; k++) {
                const double mag = spec[(size_t)k * nf + f];
                const double ph = phase[(size_t)k * nf + f];
                const double re = mag * cos(ph);
                const double im = mag * sin(ph);
                const double a = 2.0 * M_PI * k * n / nfft;
                v += 2.0 * (re * cos(a) - im * sin(a));
            }
            {
                const int k = bins - 1;          /* Nyquist: real part only, as irfft discards imag */
                const double mag = spec[(size_t)k * nf + f];
                const double re = mag * cos(phase[(size_t)k * nf + f]);
                const double a = 2.0 * M_PI * k * n / nfft;
                v += re * cos(a);
            }
            v /= nfft;
            if (start + n < len + 2 * pad) {
                acc[start + n] += (float)v * w[n];
                wsum[start + n] += w[n] * w[n];
            }
        }
    }
    /* window-sum normalisation then trim the centre padding */
    for (int i = 0; i < len; i++) {
        const float d = wsum[i + pad];
        out[i] = (d > 1e-8f) ? acc[i + pad] / d : 0.0f;
    }
    free(acc); free(wsum);
    return len;
}

/* stride-1 kernel-1 or general strided conv (used by noise_convs) */
static void convs2(const float *x, int C, int T, const float *w, const float *b,
                   int O, int K, int stride, int pad, int Tout, float *out) {
    for (int o = 0; o < O; o++) {
        float *yo = out + (size_t)o * Tout;
        const float bv = b ? b[o] : 0.0f;
        for (int t = 0; t < Tout; t++) yo[t] = bv;
        for (int i = 0; i < C; i++) {
            /* plain Conv1d weights are [out, in, K]: (o*C + i)*K.
             * Do NOT copy the ConvTranspose indexing here - a blind string replace once applied
             * the transposed layout to this function and silently broke the noise branch. */
            const float *wr = w + ((size_t)o * C + i) * K;
            const float *xi = x + (size_t)i * T;
            for (int t = 0; t < Tout; t++) {
                const int base = t * stride - pad;
                float acc = 0.0f;
                for (int k = 0; k < K; k++) {
                    const int j = base + k;
                    if (j >= 0 && j < T) acc += wr[k] * xi[j];
                }
                yo[t] += acc;
            }
        }
    }
}

static float *norm_kernel(const kokoro_convspec_t *cs) {
    /* weight_norm normalises over every dim except dim 0, so the axis follows the weight layout:
     * [out, in, K] -> per output channel;  [in, out, K] (ConvTranspose1d) -> per INPUT channel */
    const int O = cs->transposed ? cs->ci : cs->co;
    const int per = (cs->transposed ? cs->co : cs->ci) * cs->k;
    if (getenv("KOKORO_GEN_DEBUG"))
        printf("[wn] tr=%d ci=%d co=%d k=%d -> O=%d per=%d (w_g=%s)\n",
               cs->transposed, cs->ci, cs->co, cs->k, O, per, cs->w_g ? "set" : "NULL");
    float *w = (float *)malloc((size_t)O * per * sizeof(float));
    if (cs->w_g) {
        wn2(cs->w_v, cs->w_g, O, per, w);
    } else {
        memcpy(w, cs->w_v, (size_t)O * per * sizeof(float));   /* plain conv (noise_convs) */
    }
    return w;
}

int kokoro_generator(const float *har, int nf, const float *x0, int T0,
                     const kokoro_convspec_t *ups, const kokoro_resblk_t *res,
                     const kokoro_convspec_t *nconv, const kokoro_resblk_t *nres,
                     const kokoro_convspec_t *post, const float *style,
                     float *audio, float *scratch) {
    /* One allocation PER intermediate. The previous version carved cur/nxt/nsrc/tmp2/blk out of a
     * single arena with hand-computed offsets, and that produced three separate overlap bugs in this
     * port (the DurationEncoder overrun, wbuf sizing, and a noise-branch corruption that appeared
     * only after an unrelated fix changed the write pattern). Separate allocations make an overlap
     * impossible instead of something to re-audit. */
    const int MAXT = 12361, MAXC = 512;
    (void)scratch;
    float *cur = (float *)malloc((size_t)MAXC * MAXT * sizeof(float));
    float *nxt = (float *)malloc((size_t)MAXC * MAXT * sizeof(float));
    float *nsrc = (float *)malloc((size_t)MAXC * MAXT * sizeof(float));
    float *tmp2 = (float *)malloc((size_t)MAXC * MAXT * sizeof(float));
    /* blk must hold a full resblock: kernel C*C*11 plus three C*T streams */
    float *blk = (float *)malloc(((size_t)512 * 512 * 11 + 3 * (size_t)512 * MAXT + 4096) * sizeof(float));
    if (!cur || !nxt || !nsrc || !tmp2 || !blk) {
        free(cur); free(nxt); free(nsrc); free(tmp2); free(blk);
        fprintf(stderr, "[gen] allocation failed\n");
        return -1;
    }

    int C = 512, T = T0;
    memcpy(cur, x0, (size_t)C * T * sizeof(float));

    for (int i = 0; i < 2; i++) {
        if (getenv("KOKORO_GEN_DEBUG")) printf("[gen] stage %d in C=%d T=%d\n", i, C, T);
        leaky2(cur, (size_t)C * T, 0.1f);

        /* x_source = noise_res[i](noise_conv[i](har))  - conv is weight-normalised too */
        const int nT = (nf + 2 * nconv[i].pad - nconv[i].k) / nconv[i].stride + 1;
        {
            float *wk = norm_kernel(&nconv[i]);
            convs2(har, 22, nf, wk, nconv[i].b, nconv[i].co, nconv[i].k,
                   nconv[i].stride, nconv[i].pad, nT, nsrc);
            free(wk);
            if (i == 0) dbg2("gen_nconv0", nsrc, nconv[i].co, nT);
            kokoro_resblock(&nres[i], nsrc, nT, style, tmp2, blk);
            memcpy(nsrc, tmp2, (size_t)nconv[i].co * nT * sizeof(float));
            if (i == 0) dbg2("gen_noise0", nsrc, nconv[i].co, nT);
        }

        if (getenv("KOKORO_GEN_DEBUG")) printf("[gen]   noise done nT=%d\n", nT);
        /* x = ups[i](x); reflection pad on the last stage */
        const int Tu = (T - 1) * ups[i].stride - 2 * ups[i].pad + ups[i].k;
        memcpy(tmp2, cur, (size_t)C * T * sizeof(float));
        {
            float *wk = norm_kernel(&ups[i]);
            convt(tmp2, C, T, wk, ups[i].b, ups[i].co, ups[i].k, ups[i].stride,
                  ups[i].pad, Tu, cur);
            free(wk);
        }
        if (i == 0) dbg2("gen_ups0", cur, ups[i].co, Tu);
        C = ups[i].co;
        T = Tu;
        if (i == 1) {
            reflect_pad1(cur, C, T, tmp2);
            memcpy(cur, tmp2, (size_t)C * (T + 1) * sizeof(float));
            T = T + 1;
        }
        {
            const int n = nT < T ? nT : T;
            for (int c = 0; c < C; c++)
                for (int t = 0; t < n; t++) cur[(size_t)c * T + t] += nsrc[(size_t)c * nT + t];
            if (i == 0) dbg2("gen_s0pre", cur, C, T);
        }

        if (getenv("KOKORO_GEN_DEBUG")) printf("[gen]   ups done C=%d T=%d\n", C, T);
        /* mean of the three resblocks at this stage */
        for (int j = 0; j < 3; j++) {
            kokoro_resblock(&res[i * 3 + j], cur, T, style, tmp2, blk);
            if (j == 0) memcpy(nxt, tmp2, (size_t)C * T * sizeof(float));
            else for (size_t z = 0; z < (size_t)C * T; z++) nxt[z] += tmp2[z];
        }
        for (size_t z = 0; z < (size_t)C * T; z++) cur[z] = nxt[z] / 3.0f;
        if (i == 0) dbg2("gen_s0", cur, C, T);
    }

    if (getenv("KOKORO_GEN_DEBUG")) printf("[gen] loop done C=%d T=%d\n", C, T);
    dbg2("gen_pre", cur, C, T);
    leaky2(cur, (size_t)C * T, 0.01f);
    {
        float *wk = norm_kernel(post);
        convs2(cur, C, T, wk, post->b, post->co, post->k, 1, post->pad, T, nxt);
        free(wk);
    }

    dbg2("gen_post", nxt, post->co, T);
    const int bins = 11;
    float *spec = (float *)malloc((size_t)bins * T * sizeof(float));
    float *ph = (float *)malloc((size_t)bins * T * sizeof(float));
    for (int k = 0; k < bins; k++)
        for (int t = 0; t < T; t++) {
            spec[(size_t)k * T + t] = expf(nxt[(size_t)k * T + t]);
            ph[(size_t)k * T + t] = sinf(nxt[(size_t)(bins + k) * T + t]);
        }
    dbg2("gen_spec", spec, bins, T);
    dbg2("gen_phase", ph, bins, T);
    const int len = kokoro_istft(spec, ph, bins, T, audio);
    free(spec); free(ph);
    free(cur); free(nxt); free(nsrc); free(tmp2); free(blk);
    return len;
}
