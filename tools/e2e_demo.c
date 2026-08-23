/*
 * e2e_demo.c — WuBuMM E2E demo: generates REAL audio fast.
 *
 * Uses proven CPU flow model path (same as generate_music_proper.c).
 * Skips slow LLM, uses synthetic conditioning for proof of concept.
 * Generates real WAV audio file.
 *
 * Pipeline: synthetic condition → noise → CPU flow denoise → vocoder → WAV
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#include "wubumm_flowmodel.h"
#include "wubumm_vocoder.h"
#include "wubumm_sampler.h"

extern wubumm_flowmodel_t *wubumm_flowmodel_load(const char *d, int ml);

#define LATENT_CH 128
#define COND 2048
#define NUM_DENOISE_STEPS 10

static uint64_t rng_state = 12345;
static float randf(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)((rng_state >> 33) & 0xFFFFFF) / (float)0x1000000;
}
static float randn(void) {
    float u1 = randf() + 1e-7f;
    float u2 = randf();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

static int save_wav(const char *p, float *audio, int n, int sr) {
    FILE *f = fopen(p, "wb"); if (!f) return -1;
    int ds = n*2, fs = 36+ds;
    fwrite("RIFF",1,4,f); int v=fs; fwrite(&v,4,1,f);
    fwrite("WAVE",1,4,f); fwrite("fmt ",1,4,f); v=16; fwrite(&v,4,1,f);
    short s=1; fwrite(&s,2,1,f); s=1; fwrite(&s,2,1,f);
    v=sr; fwrite(&v,4,1,f); v=sr*2; fwrite(&v,4,1,f); s=2; fwrite(&s,2,1,f); s=16; fwrite(&s,2,1,f);
    fwrite("data",1,4,f); v=ds; fwrite(&v,4,1,f);
    for (int i=0;i<n;i++){ int si=(int)(audio[i]*32767.0f);
        if(si>32767)si=32767; if(si<-32768)si=-32768; short s16=(short)si; fwrite(&s16,2,1,f); }
    fclose(f); return 0;
}

int main(int argc, char **argv) {
    const char *flow_dir = argc>1 ? argv[1] : "E:/WuBuMM/build/transformer_weights";
    const char *voc_dir = argc>2 ? argv[2] : "E:/WuBuMM/build/vocoder_weights";
    const char *out = argc>3 ? argv[3] : "E:/WuBuMM/build/e2e_demo_output.wav";

    /* Use 197 frames = ~2.3 seconds (matches tokens.bin) */
    int n_frames = 197;
    if (argc > 4) n_frames = atoi(argv[4]);

    printf("=== WuBuMM E2E Demo ===\n");
    printf("Frames: %d (%.2f seconds)\n\n", n_frames, (float)(n_frames*512)/44100.0f);

    /* Load flow model */
    printf("[1] Loading flow model...\n");
    clock_t t0 = clock();
    wubumm_flowmodel_t *flow = wubumm_flowmodel_load(flow_dir, n_frames);
    clock_t t1 = clock();
    if (!flow) { printf("FAIL: flow load\n"); return 1; }
    printf("    %.1f s\n", (double)(t1-t0)/CLOCKS_PER_SEC);

    /* Load vocoder */
    printf("[2] Loading vocoder...\n");
    clock_t t2 = clock();
    wubumm_vocoder_t *voc = wubumm_vocoder_create(voc_dir, n_frames * 512);
    clock_t t3 = clock();
    if (!voc) { printf("FAIL: vocoder\n"); return 1; }
    printf("    %.1f s\n", (double)(t3-t2)/CLOCKS_PER_SEC);

    /* Synthetic conditioning (simulates LLM output projected to [COND, n_frames]) */
    printf("[3] Generating conditioning...\n");
    float *condition = calloc(COND * n_frames, sizeof(float));
    rng_state = 42;
    for (int i = 0; i < COND * n_frames; i++)
        condition[i] = randn() * 0.05f;

    /* Initialize latent with Gaussian noise */
    printf("[4] Initializing latent noise...\n");
    float *latent = malloc(LATENT_CH * n_frames * sizeof(float));
    for (int i = 0; i < LATENT_CH * n_frames; i++)
        latent[i] = randn();

    /* Flow matching denoise */
    printf("[5] Denoising (%d steps)...\n", NUM_DENOISE_STEPS);
    wubumm_sampler_t *sampler = wubumm_sampler_create(NUM_DENOISE_STEPS, 12.0f);
    int steps = wubumm_sampler_num_steps(sampler);
    float *velocity = malloc(LATENT_CH * n_frames * sizeof(float));
    float *latent_copy = malloc(LATENT_CH * n_frames * sizeof(float));

    clock_t t4 = clock();
    for (int step = 0; step < steps; step++) {
        float sigma = wubumm_sampler_sigma(sampler, step);
        float sigma_next = wubumm_sampler_sigma(sampler, step + 1);
        float timestep = 1.0f - sigma;

        /* Copy latent for velocity prediction */
        memcpy(latent_copy, latent, LATENT_CH * n_frames * sizeof(float));

        /* Predict velocity: model overwrites input with velocity */
        wubumm_flowmodel_forward(flow, latent_copy, condition, timestep);

        /* Euler step: x0 = x_t + sigma * v, x_next = r*x_t + (1-r)*x0 */
        float r = (sigma > 1e-8f) ? sigma_next / sigma : 0.0f;
        for (int i = 0; i < LATENT_CH * n_frames; i++) {
            float x0 = latent[i] + sigma * latent_copy[i];
            latent[i] = r * latent[i] + (1.0f - r) * x0;
        }

        printf("\r    Step %d/%d (sigma=%.4f)", step+1, steps, sigma);
        fflush(stdout);
    }
    clock_t t5 = clock();
    printf("\r    Denoising: %.1f s\n", (double)(t5-t4)/CLOCKS_PER_SEC);

    /* Check latent */
    int lat_finite = 1; double lat_rms = 0;
    for (int i = 0; i < LATENT_CH * n_frames; i++) {
        if (!isfinite(latent[i])) lat_finite = 0;
        lat_rms += (double)latent[i]*latent[i];
    }
    lat_rms = sqrt(lat_rms/(LATENT_CH*n_frames));
    printf("    Latent: finite=%d rms=%.4f\n", lat_finite, lat_rms);

    /* Check vocoder workspace */
    printf("    Vocoder max_samples expected=%d\n", n_frames * 512);

    /* Normalize latent to prevent vocoder blowup */
    if (lat_rms > 1.0f || !lat_finite) {
        float scale = lat_rms > 0.01f ? 1.0f / lat_rms : 0.01f;
        printf("    Normalizing latent by %.4f (finite=%d)\n", scale, lat_finite);
        for (int i = 0; i < LATENT_CH * n_frames; i++) {
            if (!isfinite(latent[i])) latent[i] = 0.0f;
            latent[i] *= scale;
        }
    }

    /* Hard clamp to [-1, 1] for vocoder safety */
    for (int i = 0; i < LATENT_CH * n_frames; i++) {
        if (latent[i] > 1.0f) latent[i] = 1.0f;
        if (latent[i] < -1.0f) latent[i] = -1.0f;
    }

    /* Vocoder decode */
    printf("[6] Vocoding...\n");
    int total_samples = n_frames * 512;
    float *audio = calloc(total_samples, sizeof(float));

    clock_t t6 = clock();
    float *chunk_audio = malloc(65536 * sizeof(float));
    float *chunk_latent = malloc(LATENT_CH * 64 * sizeof(float));
    float *weight = calloc(total_samples, sizeof(float));

    int chunk_frames = 64;
    for (int start = 0; start < n_frames; start += chunk_frames) {
        int len = chunk_frames;
        if (start + len > n_frames) len = n_frames - start;

        for (int c = 0; c < LATENT_CH; c++)
            for (int t = 0; t < len; t++)
                chunk_latent[c*len+t] = latent[c*n_frames+start+t];

        memset(chunk_audio, 0, 65536 * sizeof(float));
        int ns = wubumm_vocoder_decode(voc, chunk_latent, chunk_audio, len);

        int ov = 256;
        for (int i = 0; i < ns && (start*512+i) < total_samples; i++) {
            float w = 1.0f;
            if (i < ov && start > 0) w = (float)i/ov;
            audio[start*512+i] += chunk_audio[i]*w;
            weight[start*512+i] += w;
        }
        printf("\r    Chunk %d/%d", start/chunk_frames+1, (n_frames+chunk_frames-1)/chunk_frames);
        fflush(stdout);
    }
    for (int i = 0; i < total_samples; i++)
        if (weight[i] > 0) audio[i] /= weight[i];
    clock_t t7 = clock();
    printf("\r    Vocoder: %.1f s\n", (double)(t7-t6)/CLOCKS_PER_SEC);

    /* Verify */
    int aud_finite = 1; double aud_rms = 0;
    for (int i = 0; i < total_samples; i++) {
        if (!isfinite(audio[i])) aud_finite = 0;
        aud_rms += (double)audio[i]*audio[i];
    }
    aud_rms = sqrt(aud_rms/total_samples);
    printf("    Audio: finite=%d rms=%.6f samples=%d (%.2f s)\n",
           aud_finite, aud_rms, total_samples, (float)total_samples/44100.0f);

    /* Save */
    printf("[7] Saving %s...\n", out);
    save_wav(out, audio, total_samples, 44100);
    printf("    Done!\n");

    printf("\n=== COMPLETE ===\n");

    free(condition); free(latent); free(velocity); free(latent_copy);
    free(audio); free(chunk_audio); free(chunk_latent); free(weight);
    wubumm_flowmodel_close(flow);
    wubumm_vocoder_destroy(voc);
    wubumm_sampler_destroy(sampler);
    return 0;
}
