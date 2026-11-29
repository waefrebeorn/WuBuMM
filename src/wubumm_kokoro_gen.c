/*
 * wubumm_kokoro_gen.c - WuBuMM engine: harmonic source + STFT for the Kokoro generator, C11.
 *
 * SineGen (non-pulse path), transcribed from kokoro/istftnet.py:
 *   rad      = (f0 * harmonic_number / 24000) mod 1          per harmonic
 *   rad[0]  += rand_ini            (initial phase, ZEROED here - see below)
 *   rad      = interpolate(rad, 1/300)  -> per-frame
 *   phase    = cumsum(rad) * 2*pi
 *   phase    = interpolate(phase*300, x300) -> per-sample (piecewise linear)
 *   sines    = sin(phase)
 *   waves    = sines * 0.1
 *   waves    = waves * uv + noise_amp * randn        (noise ZEROED for parity)
 *   merge    = tanh(linear(9 -> 1))
 *
 * The model has TWO unseeded RNG sources: torch.randn_like (additive noise) and torch.rand
 * (rand_ini, the initial phase of each of the 8 harmonics; only the fundamental is explicitly
 * zeroed by the shipped code). Both are disabled here, so this produces the deterministic member of
 * the model's output distribution and can be compared bit-for-bit against the reference.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include "wubumm_kokoro.h"

#define GEN_SR 24000.0f
#define GEN_SCALE 300          /* prod(upsample_rates) * hop = 10 * 6 * 5 */
#define GEN_HARM 8             /* harmonic_num; dim = 9 */
#define GEN_SINE_AMP 0.1f
#define GEN_VOICED 10.0f
#define GEN_NFFT 20
#define GEN_HOP 5

/* linear interpolation from F frames to F*300 samples, matching F.interpolate(x*300, x300) */
static void up_linear_x300(const float *phase_f, int F, float *out) {
    /* torch linear interpolation with align_corners=False on a length-F -> length-F*300 grid:
     * sample position p = (i + 0.5) * F / (F*300) - 0.5 in input coordinates */
    const int L = F * GEN_SCALE;
    for (int i = 0; i < L; i++) {
        /* torch multiplies by the reciprocal scale rather than dividing by it, and the two
         * round differently - with phases reaching ~5e4 rad that difference is visible. */
        float src = ((float)i + 0.5f) * (1.0f / (float)GEN_SCALE) - 0.5f;
        if (src < 0.0f) src = 0.0f;
        if (src > F - 1) src = (float)(F - 1);
        const int i0 = (int)floorf(src);
        const int i1 = i0 + 1 < F ? i0 + 1 : F - 1;
        const float t = src - (float)i0;
        out[i] = (1.0f - t) * phase_f[i0] + t * phase_f[i1];
    }
}

static void dbgg(const char *tag, const float *v, int n) {
    const char *dir = getenv("KOKORO_DEBUG");
    if (!dir || !*dir) return;
    char path[512];
    snprintf(path, sizeof(path), "%s/c_%s.bin", dir, tag);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    int hdr[2] = {1, n};
    fwrite(hdr, 4, 2, f);
    fwrite(v, sizeof(float), (size_t)n, f);
    fclose(f);
}

/* Build the single-channel excitation from f0 at FRAME rate. out has F*GEN_SCALE samples. */
void kokoro_sine_source(const float *f0_frames, int F, const float *lin_w, const float *lin_b,
                        float *out) {
    const int L = F * GEN_SCALE;
    float *sines = (float *)malloc((size_t)L * (GEN_HARM + 1) * sizeof(float));
    float *phase_f = (float *)malloc((size_t)F * sizeof(float));
    float *rad_f = (float *)malloc((size_t)F * sizeof(float));

    for (int h = 0; h <= GEN_HARM; h++) {
        /* rad_values = (f0 * (h+1) / sr) mod 1.
         * Must be done in float32 in the same order as the reference (multiply, divide, then mod):
         * torch computes in float32, and a double computation here differs by ~1e-7 per frame. That
         * tiny error accumulates through cumsum and is then multiplied by upsample_scale (300), so
         * it lands as a 0.06 rad phase error - enough to visibly move the waveform. */
        for (int f = 0; f < F; f++) {
            const float fn = f0_frames[f] * (float)(h + 1);
            const float q = fn / GEN_SR;
            const float fl = floorf(q);
            rad_f[f] = q - fl;
        }
        /* rand_ini[:,0] = 0 in the shipped code; we zero all harmonics (documented above) */
        /* torch.cumsum runs in float32, so accumulate in float32 as well: a double accumulator
         * here is MORE accurate but produces a different phase, and the phase is multiplied by
         * ~5500 rad before sin(), where a 1e-5 relative difference becomes a 6e-2 absolute one. */
        float acc = 0.0f;
        for (int f = 0; f < F; f++) {
            acc += rad_f[f];
            phase_f[f] = acc * 6.28318530717958647692f;
        }
        if (h == 0) dbgg("src_rad_f", rad_f, F);
        for (int f = 0; f < F; f++) phase_f[f] *= GEN_SCALE;
        if (h == 0) {
            float tmp[4096];
            for (int f = 0; f < F && f < 4096; f++) tmp[f] = phase_f[f];
            dbgg("src_phase_f", tmp, F);
        }
        up_linear_x300(phase_f, F, sines + (size_t)h * L);
        if (h == 0) dbgg("src_phase_up", sines, L);
        /* sin() is computed in double: the phase reaches ~5e4 rad for the upper harmonics, where
         * float32 range reduction is inaccurate. torch promotes to double here, so sinf() alone
         * diverges from it by an amount that grows with the harmonic number. */
        for (int i = 0; i < L; i++)
            sines[(size_t)h * L + i] = (float)sin((double)sines[(size_t)h * L + i]) * GEN_SINE_AMP;

    }

    {   /* dump all harmonics before gating, for a per-harmonic comparison */
        float *allh = (float *)malloc((size_t)L * (GEN_HARM + 1) * sizeof(float));
        for (int h = 0; h <= GEN_HARM; h++)
            memcpy(allh + (size_t)h * L, sines + (size_t)h * L, (size_t)L * sizeof(float));
        for (int h = 0; h <= GEN_HARM; h++)
            for (int i = 0; i < L; i++) allh[(size_t)h * L + i] /= GEN_SINE_AMP;   /* ref has no amp */
        const char *dir = getenv("KOKORO_DEBUG");
        if (dir && *dir) {
            char path[512];
            snprintf(path, sizeof(path), "%s/c_src_sines_all.bin", dir);
            FILE *f = fopen(path, "wb");
            if (f) {
                int hdr[2] = {9, L};
                fwrite(hdr, 4, 2, f);
                fwrite(allh, sizeof(float), (size_t)9 * L, f);
                fclose(f);
            }
        }
        free(allh);
    }

    /* uv gating: voiced where f0 > threshold. Noise is disabled, so unvoiced frames are 0. */
    for (int f = 0; f < F; f++) {
        if (f0_frames[f] > GEN_VOICED) continue;
        for (int h = 0; h <= GEN_HARM; h++)
            memset(sines + (size_t)h * L + (size_t)f * GEN_SCALE, 0,
                   sizeof(float) * GEN_SCALE);
    }

    /* merge = tanh(sum_h lin_w[h] * sine_h + lin_b) */
    for (int i = 0; i < L; i++) {
        float acc = lin_b ? lin_b[0] : 0.0f;
        for (int h = 0; h <= GEN_HARM; h++) acc += lin_w[h] * sines[(size_t)h * L + i];
        out[i] = tanhf(acc);
    }
    free(sines); free(phase_f); free(rad_f);
}

static void hann_window(int n, float *w) {
    for (int i = 0; i < n; i++) w[i] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * i / n));  /* periodic */
}

/* reflect index for a padded position */
static int reflect_idx(int i, int L) {
    while (i < 0 || i >= L) {
        if (i < 0) i = -i;
        else i = 2 * L - 2 - i;
    }
    return i;
}

/* torch.stft(center=True): reflect-pad by n_fft/2, frame with hop, hann window, rfft.
 * Returns the number of frames; fills mag and phase as [bins, frames] with bins = n_fft/2+1. */
int kokoro_stft(const float *x, int L, float *mag, float *phase) {
    const int pad = GEN_NFFT / 2;
    const int bins = GEN_NFFT / 2 + 1;
    const int nf = (L + 2 * pad - GEN_NFFT) / GEN_HOP + 1;
    float w[GEN_NFFT];
    hann_window(GEN_NFFT, w);

    float frame[GEN_NFFT];
    for (int f = 0; f < nf; f++) {
        const int start = f * GEN_HOP - pad;
        for (int n = 0; n < GEN_NFFT; n++) frame[n] = x[reflect_idx(start + n, L)] * w[n];
        for (int k = 0; k < bins; k++) {
            double re = 0.0, im = 0.0;
            for (int n = 0; n < GEN_NFFT; n++) {
                const double a = -2.0 * M_PI * k * n / GEN_NFFT;
                re += frame[n] * cos(a);
                im += frame[n] * sin(a);
            }
            mag[(size_t)k * nf + f] = (float)sqrt(re * re + im * im);
            phase[(size_t)k * nf + f] = (float)atan2(im, re);
        }
    }
    return nf;
}

int kokoro_stft_frames(int L) {
    const int pad = GEN_NFFT / 2;
    return (L + 2 * pad - GEN_NFFT) / GEN_HOP + 1;
}
