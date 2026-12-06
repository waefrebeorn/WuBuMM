/* tools/clipproj_cond.c — the complete ClipProj conditioning stage, C11, no Python.
 *
 * Replaces the old linear-only post step, which silently dropped two things the published
 * "-mlp" matrices require:
 *   1. per-token standardisation with mean_in/std_in and re-scaling with std_out/mean_out
 *   2. the residual network  d_in -> 16384 -> 5120 with GELU in between, ADDED to the linear result
 *      (CALIBRATION.md: "The -mlp files add the output of a small residual network fed the same
 *      standardised input"; modules are Linear, GELU, Linear with the output layer zero-initialised)
 *
 * Formula, exactly as documented:
 *   x    = (h - mean_in) / std_in
 *   cond = x @ W * std_out + mean_out   +   mlp2( gelu( mlp0(x) ) )
 *
 * Input  : embedding file with an [int32 seq][int32 d_in] header (the encoder's output).
 * Output : conditioning file with an [int32 seq][int32 d_out] header (what the engine consumes).
 *
 * Build: cc -std=c11 -O2 -mavx2 -mfma -fopenmp -Isrc tools/clipproj_cond.c src/wubumm_safetensors.c \
 *            src/wubumm_convrot.c -lm -o build/clipproj_cond.exe
 * Usage: clipproj_cond <embeds.f32> <clipproj.safetensors> <out_cond.f32>
 */
#include "wubumm_safetensors.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Widths are derived, never compiled in: d_in from the embeds header (cross-checked against
   mean_in's shape), d_out from mean_out's shape, d_mid from mlp.0.weight's shape. */
static int D_IN, D_MID, D_OUT;

static float *get_f32(wubumm_st_t *st, const char *name, size_t n)
{
    float *p = malloc(n * sizeof(float));
    if (!p) { fprintf(stderr, "OOM %s\n", name); return NULL; }
    if (wubumm_st_get_f32_direct(st, name, p, n) == 0) return p;
    if (wubumm_st_get_f16_as_f32(st, name, p, n) == 0) return p;
    fprintf(stderr, "FAIL: cannot read %s\n", name);
    free(p);
    return NULL;
}

/* Exact erf GELU, which is torch.nn.GELU()'s default. The tanh approximation is not used because
 * this feeds a denoiser directly and the two disagree at the tails. */
static float gelu(float x)
{
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: %s <embeds.f32> <clipproj.safetensors> <out_cond.f32>\n", argv[0]);
        return 1;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("embeds"); return 1; }
    int hdr[2] = {0, 0};
    if (fread(hdr, sizeof(int), 2, f) != 2) { fclose(f); return 1; }
    if (hdr[0] <= 0 || hdr[1] <= 0) {
        fprintf(stderr, "embeds header says [%d][%d], expected [seq][d_in>0]\n", hdr[0], hdr[1]);
        fclose(f);
        return 1;
    }
    const int seq = hdr[0];
    D_IN = hdr[1];
    float *h = malloc((size_t)seq * D_IN * sizeof(float));
    if (!h || fread(h, sizeof(float), (size_t)seq * D_IN, f) != (size_t)seq * D_IN) {
        fprintf(stderr, "short read on embeds\n");
        fclose(f);
        return 1;
    }
    fclose(f);

    wubumm_st_t *st = wubumm_st_open(argv[2]);
    if (!st) { fprintf(stderr, "cannot open %s\n", argv[2]); return 1; }

    {
        const st_tensor_info_t *ti_mi = wubumm_st_find(st, "mean_in");
        const st_tensor_info_t *ti_mo = wubumm_st_find(st, "mean_out");
        const st_tensor_info_t *ti_w0 = wubumm_st_find(st, "mlp.0.weight");
        if (!ti_mi || !ti_mo || !ti_w0 || ti_mi->ndim < 1 || ti_mo->ndim < 1 || ti_w0->ndim < 2) {
            fprintf(stderr, "clipproj checkpoint missing mean_in/mean_out/mlp.0.weight shapes\n");
            wubumm_st_close(st);
            return 1;
        }
        if ((int)ti_mi->shape[0] != D_IN) {
            fprintf(stderr, "embeds d_in=%d but checkpoint mean_in=%d\n", D_IN, (int)ti_mi->shape[0]);
            wubumm_st_close(st);
            return 1;
        }
        D_OUT = (int)ti_mo->shape[0];
        D_MID = (int)ti_w0->shape[0];
        printf("clipproj: derived d_in=%d d_mid=%d d_out=%d from header+checkpoint\n", D_IN, D_MID, D_OUT);
    }

    float *W    = get_f32(st, "W",        (size_t)D_IN * D_OUT);
    float *m_in = get_f32(st, "mean_in",  D_IN);
    float *s_in = get_f32(st, "std_in",   D_IN);
    float *m_o  = get_f32(st, "mean_out", D_OUT);
    float *s_o  = get_f32(st, "std_out",  D_OUT);
    float *w0   = get_f32(st, "mlp.0.weight", (size_t)D_MID * D_IN);
    float *b0   = get_f32(st, "mlp.0.bias",   D_MID);
    float *w2   = get_f32(st, "mlp.2.weight", (size_t)D_OUT * D_MID);
    float *b2   = get_f32(st, "mlp.2.bias",   D_OUT);
    wubumm_st_close(st);
    if (!W || !m_in || !s_in || !m_o || !s_o || !w0 || !b0 || !w2 || !b2) return 1;

    printf("clipproj: seq=%d  linear %dx%d + residual %d->%d->%d (GELU)\n",
           seq, D_IN, D_OUT, D_IN, D_MID, D_OUT);

    float *x   = malloc((size_t)D_IN * sizeof(float));
    float *mid = malloc((size_t)D_MID * sizeof(float));
    float *out = malloc((size_t)seq * D_OUT * sizeof(float));
    if (!x || !mid || !out) { fprintf(stderr, "OOM workspace\n"); return 1; }

    for (int t = 0; t < seq; t++) {
        const float *hr = h + (size_t)t * D_IN;
        for (int i = 0; i < D_IN; i++) {
            const float den = (s_in[i] != 0.0f) ? s_in[i] : 1.0f;
            x[i] = (hr[i] - m_in[i]) / den;
        }
        float *o = out + (size_t)t * D_OUT;

        /* ridge: o = (x @ W) * std_out + mean_out */
        for (int j = 0; j < D_OUT; j++) o[j] = 0.0f;
        for (int i = 0; i < D_IN; i++) {
            const float xi = x[i];
            if (xi == 0.0f) continue;
            const float *wrow = W + (size_t)i * D_OUT;   /* W stored [d_in][d_out] */
            for (int j = 0; j < D_OUT; j++) o[j] += xi * wrow[j];
        }
        for (int j = 0; j < D_OUT; j++) o[j] = o[j] * s_o[j] + m_o[j];

        /* residual: mid = gelu(x @ w0^T + b0), w0 stored [16384][d_in] */
        for (int k = 0; k < D_MID; k++) mid[k] = 0.0f;
        for (int i = 0; i < D_IN; i++) {
            const float xi = x[i];
            if (xi == 0.0f) continue;
            for (int k = 0; k < D_MID; k++) mid[k] += xi * w0[(size_t)k * D_IN + i];
        }
        for (int k = 0; k < D_MID; k++) mid[k] = gelu(mid[k] + b0[k]);

        /* o += mid @ w2^T + b2, w2 stored [d_out][16384] */
        for (int j = 0; j < D_OUT; j++) {
            float acc = b2[j];
            const float *wrow = w2 + (size_t)j * D_MID;
            for (int k = 0; k < D_MID; k++) acc += mid[k] * wrow[k];
            o[j] += acc;
        }
        if ((t & 7) == 0) { printf("  token %d/%d\n", t + 1, seq); fflush(stdout); }
    }

    FILE *fo = fopen(argv[3], "wb");
    if (!fo) { perror("out"); return 1; }
    int ohdr[2] = {seq, D_OUT};
    fwrite(ohdr, sizeof(int), 2, fo);
    fwrite(out, sizeof(float), (size_t)seq * D_OUT, fo);
    fclose(fo);
    printf("clipproj: wrote %s  [%d x %d]\n", argv[3], seq, D_OUT);

    free(x); free(mid); free(out); free(h);
    free(W); free(m_in); free(s_in); free(m_o); free(s_o);
    free(w0); free(b0); free(w2); free(b2);
    return 0;
}
