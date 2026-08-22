/*
 * dbg_denoise.c — WuBuMM static-root-cause verifier.
 *
 * Isolated from the 8B LLM: loads ONLY the flow-matching denoiser + vocoder,
 * runs an UNCONDITIONAL denoise (condition = zeros) with the GPU weight upload,
 * and reports spectral metrics that distinguish real audio from white static:
 *   - audio_rms              (static and music both ~0.1-0.3, not discriminative alone)
 *   - rms_std / rms_mean      (music varies frame-to-frame; static is ~flat -> ratio ~0)
 *   - spectral_flatness       (geometric/arithmetic mean of |FFT|; white noise -> ~1.0,
 *                              tonal/real music -> << 1)
 *   - zero_crossing_rate      (white noise -> very high; music -> moderate)
 *
 * If the GPU upload bug is present (g_nlayers=0), the denoiser runs 0 blocks and
 * the latent is a near-identity transform of Gaussian noise -> the vocoder emits
 * white static (flatness ~1.0). After the fix (upload_weights called), the 36
 * blocks actually denoise and the output should show flatness well below 1 and a
 * varying RMS envelope.
 *
 * Self-contained diagnostic. Reuses wubumm_flowmodel_* + wubumm_vocoder_*.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include "wubumm_flowmodel.h"
#include "wubumm_vocoder.h"
#include "wubumm_sampler.h"
#include "wubumm_gpu.h"

#define LATENT_CH 128
#define COND 2048
#define N_FRAMES 8            /* tiny: just measure latent/vocoder scale */
#define N_STEPS 2
#define SR 44100

static uint64_t rng_state = 42;
static float randf(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)((rng_state >> 33) & 0xFFFFFF) / (float)0x1000000;
}
static float randn(void) {
    float u1 = randf() + 1e-7f, u2 = randf();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

/* crude periodogram flatness over one window (naive DFT, diagnostic only) */
static float spectral_flatness(const float *x, int n) {
    int W = 1024; if (n < W) W = n;
    const float *w = x;
    double mag[W/2];
    for (int k = 1; k < W/2; k++) {
        double re = 0, im = 0;
        for (int t = 0; t < W; t++) {
            double ang = -2.0 * M_PI * k * t / W;
            re += w[t] * cosf((float)ang);
            im += w[t] * sinf((float)ang);
        }
        mag[k] = sqrt(re*re + im*im) + 1e-9;
    }
    double logsum = 0, arisum = 0;
    int K = W/2 - 1;
    for (int k = 1; k <= K; k++) { logsum += log(mag[k]); arisum += mag[k]; }
    double geo = exp(logsum / K);
    double arith = arisum / K;
    return (float)(geo / arith);
}

static int save_wav(const char *path, const float *audio, int samples) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int data_size = samples * 2, file_size = 36 + data_size;
    fwrite("RIFF", 1, 4, f); fwrite(&file_size, 4, 1, f); fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f);
    int v = 16; fwrite(&v, 4, 1, f);
    short s1 = 1; fwrite(&s1, 2, 1, f); fwrite(&s1, 2, 1, f);
    v = SR; fwrite(&v, 4, 1, f); v = SR * 2; fwrite(&v, 4, 1, f);
    s1 = 2; fwrite(&s1, 2, 1, f); s1 = 16; fwrite(&s1, 2, 1, f);
    fwrite("data", 1, 4, f); fwrite(&data_size, 4, 1, f);
    for (int i = 0; i < samples; i++) {
        int s = (int)(audio[i] * 32767.0f);
        if (s > 32767) s = 32767; if (s < -32768) s = -32768;
        short s16 = (short)s; fwrite(&s16, 2, 1, f);
    }
    fclose(f); return 0;
}

int main(void) {
    const char *flow_dir = "D:/WuBuMM_build/transformer_weights";
    const char *voc_dir  = "D:/WuBuMM_build/vocoder_weights";

    printf("[1] Loading flow transformer...\n");
    wubumm_flowmodel_t *flow = wubumm_flowmodel_load(flow_dir, N_FRAMES);
    if (!flow) { printf("FAIL flow load\n"); return 1; }

    printf("[2] Loading vocoder...\n");
    wubumm_vocoder_t *voc = wubumm_vocoder_create(voc_dir, N_FRAMES * 512);
    if (!voc) { printf("FAIL vocoder load\n"); return 1; }

    int cpu_only = getenv("WUBUMM_CPU_ONLY") != NULL;
    wubumm_gpu_t *gpu = NULL;
    int up = -1;
    if (!cpu_only) {
        printf("[3] GPU init + weight upload...\n");
        gpu = wubumm_gpu_create();
        wubumm_flowmodel_set_gpu(gpu);
        up = wubumm_flowmodel_gpu_upload_weights(flow);
        printf("    GPU available=%d upload=%s\n",
               wubumm_gpu_available(gpu) ? 1 : 0, up == 0 ? "OK (blocks resident)" : "FAILED -> CPU fallback");
    } else {
        printf("[3] CPU-only mode (all 36 blocks run on CPU)\n");
    }

    printf("[4] Unconditional denoise (%d frames, %d steps)...\n", N_FRAMES, N_STEPS);
    float *latent  = (float*)calloc((size_t)LATENT_CH * N_FRAMES, sizeof(float));
    float *noise   = (float*)malloc((size_t)LATENT_CH * N_FRAMES * sizeof(float));
    float *cond    = (float*)calloc((size_t)COND * N_FRAMES, sizeof(float)); /* zeros */
    for (int i = 0; i < LATENT_CH * N_FRAMES; i++) { noise[i] = randn(); latent[i] = noise[i]; }

    wubumm_sampler_t *smp = wubumm_sampler_create(N_STEPS, 12.0f);
    int steps = wubumm_sampler_num_steps(smp);
    clock_t t0 = clock();
    for (int step = 0; step < steps; step++) {
        float sigma = wubumm_sampler_sigma(smp, step);
        float sigma_next = wubumm_sampler_sigma(smp, step + 1);
        float t = 1.0f - sigma;
        wubumm_flowmodel_forward(flow, latent, cond, t);
        float r = (sigma > 1e-8f) ? sigma_next / sigma : 0.0f;
        for (int i = 0; i < LATENT_CH * N_FRAMES; i++) {
            float x0 = latent[i] + sigma * latent[i]; /* velocity written in place */
            latent[i] = r * latent[i] + (1.0f - r) * x0;
        }
    }
    double dt = (double)(clock() - t0) / CLOCKS_PER_SEC;
    wubumm_sampler_destroy(smp);
    printf("    denoise: %.1f s\n", dt);

    printf("[5] Vocoding...\n");
    int total = N_FRAMES * 512;
    float *audio = (float*)calloc(total, sizeof(float));
    int chunk = 64;
    float *ca = (float*)malloc(65536 * sizeof(float));
    float *cl = (float*)malloc((size_t)LATENT_CH * chunk * sizeof(float));
    for (int start = 0; start < N_FRAMES; start += chunk) {
        int len = chunk; if (start + len > N_FRAMES) len = N_FRAMES - start;
        for (int c = 0; c < LATENT_CH; c++)
            for (int t = 0; t < len; t++)
                cl[c * len + t] = latent[c * N_FRAMES + start + t];
        memset(ca, 0, 65536 * sizeof(float));
        wubumm_vocoder_decode(voc, cl, ca, len);
        for (int i = 0; i < len * 512 && (start*512+i) < total; i++)
            audio[start*512 + i] += ca[i];
    }
    free(ca); free(cl); free(cond); free(noise);

    /* latent stats (root-cause: is the flow output exploding or ~constant?) */
    {
        double mn=1e30, mx=-1e30, ss=0;
        long cnt=0;
        for (int c = 0; c < LATENT_CH; c++)
            for (int t = 0; t < N_FRAMES; t++) {
                float v = latent[c*N_FRAMES + t];
                if (v<mn) mn=v; if (v>mx) mx=v; ss+=v*v; cnt++;
            }
        printf("    LATENT: min=%.4f max=%.4f std=%.4f\n", mn, mx, sqrt(ss/cnt));
    }

    /* metrics */
    double ar = 0; for (int i = 0; i < total; i++) ar += (double)audio[i]*audio[i];
    float audio_rms = (float)sqrt(ar / total);
    /* rms envelope variation over 10ms windows */
    int win = SR / 100;
    double *env = (double*)malloc((size_t)(total/win+1) * sizeof(double));
    int nw = 0;
    for (int s = 0; s + win <= total; s += win) {
        double e = 0; for (int i = 0; i < win; i++) e += (double)audio[s+i]*audio[s+i];
        env[nw++] = sqrt(e / win);
    }
    double em = 0, ev = 0; for (int i = 0; i < nw; i++) em += env[i];
    em /= nw; for (int i = 0; i < nw; i++) { double d = env[i]-em; ev += d*d; }
    ev = sqrt(ev / nw);
    float flat = spectral_flatness(audio, total > 8192 ? 8192 : total);
    int zc = 0; for (int i = 1; i < total; i++) if ((audio[i] >= 0) != (audio[i-1] >= 0)) zc++;
    float zcr = (float)zc / total;

    printf("    audio_rms=%.4f  rms_env_std/mean=%.3f  spectral_flatness=%.4f  zcr=%.4f\n",
           audio_rms, (float)(em > 1e-6 ? ev/em : 0), flat, zcr);
    printf("    INTERP: flatness~1.0 + zcr~0.5 + env ratio~0 => WHITE STATIC; "
           "flatness<<1 + varying env => real denoised audio\n");

    save_wav("D:/WuBuMM_build/dbg_denoise_output.wav", audio, total);
    printf("[6] Saved D:/WuBuMM_build/dbg_denoise_output.wav\n");

    free(latent); free(audio); free(env);
    wubumm_flowmodel_close(flow); wubumm_vocoder_destroy(voc); wubumm_gpu_destroy(gpu);
    return 0;
}
