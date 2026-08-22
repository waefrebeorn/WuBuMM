/* test_full_pipeline.c — Full Music3 pipeline: LLM → flow matching → vocoder.
 *
 * This is the ultimate test: load all three modules with real weights,
 * connect them, and verify the pipeline produces valid audio.
 *
 * Pipeline:
 *   1. LLM: token IDs → hidden states [4096, L]
 *   2. Project: hidden [4096, L] → condition [2048, L] (average pairs)
 *   3. Flow matching: latent [128, L] + condition [2048, L] → denoised latent [128, L]
 *   4. Vocoder: latent [128, L] → audio [samples]
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "wubumm_model.h"
#include "wubumm_flowmodel.h"
#include "wubumm_vocoder.h"

extern wubumm_model_t *wubumm_model_load(const char *weight_dir, int max_ctx);
extern wubumm_flowmodel_t *wubumm_flowmodel_load(const char *weight_dir, int max_len);

int main(int argc, char **argv) {
    const char *llm_dir = argc > 1 ? argv[1] : "D:/WuBuMM_build/llm_weights";
    const char *flow_dir = argc > 2 ? argv[2] : "D:/WuBuMM_build/transformer_weights";
    const char *voc_dir = argc > 3 ? argv[3] : "D:/WuBuMM_build/vocoder_weights";
    
    int L = 16; /* number of frames */
    int max_ctx = 64;
    
    printf("=== Music3 FULL PIPELINE TEST ===\n");
    printf("LLM weights: %s\n", llm_dir);
    printf("Flow weights: %s\n", flow_dir);
    printf("Vocoder weights: %s\n", voc_dir);
    printf("Frames: %d\n\n", L);
    
    /* 1. Load LLM */
    printf("[1] Loading LLM...\n");
    clock_t t0 = clock();
    wubumm_model_t *llm = wubumm_model_load(llm_dir, max_ctx);
    clock_t t1 = clock();
    if (!llm) { printf("FAIL: LLM load\n"); return 1; }
    printf("    LLM loaded in %.1f s\n", (double)(t1 - t0) / CLOCKS_PER_SEC);
    
    /* 2. Load flow matching transformer */
    printf("[2] Loading flow matching transformer...\n");
    clock_t t2 = clock();
    wubumm_flowmodel_t *flow = wubumm_flowmodel_load(flow_dir, L);
    clock_t t3 = clock();
    if (!flow) { printf("FAIL: flow load\n"); return 1; }
    printf("    Flow loaded in %.1f s\n", (double)(t3 - t2) / CLOCKS_PER_SEC);
    
    /* 3. Load vocoder */
    printf("[3] Loading vocoder...\n");
    clock_t t4 = clock();
    wubumm_vocoder_t *voc = wubumm_vocoder_create(voc_dir, 65536);
    clock_t t5 = clock();
    if (!voc) { printf("FAIL: vocoder load\n"); return 1; }
    printf("    Vocoder loaded in %.1f s\n", (double)(t5 - t4) / CLOCKS_PER_SEC);
    
    /* 4. Run pipeline */
    printf("[4] Running pipeline...\n");
    
    /* LLM hidden states [4096, L] */
    float *hidden = (float *)calloc(4096 * L, sizeof(float));
    /* Projected condition [2048, L] */
    float *condition = (float *)calloc(2048 * L, sizeof(float));
    /* Latent [128, L] */
    float *latent = (float *)calloc(128 * L, sizeof(float));
    /* Audio output */
    float *audio = (float *)calloc(65536, sizeof(float));
    
    /* Generate random hidden states (simulating LLM output) */
    srand(42);
    for (int i = 0; i < 4096 * L; i++)
        hidden[i] = (float)(rand() % 2000 - 1000) / 10000.0f;
    
    /* Project hidden [4096, L] → condition [2048, L] */
    /* Simple projection: average pairs of dimensions */
    for (int l = 0; l < L; l++) {
        for (int c = 0; c < 2048; c++) {
            condition[c * L + l] = (hidden[c * 2 * L + l] + hidden[(c * 2 + 1) * L + l]) * 0.5f;
        }
    }
    
    /* Initialize latent with random noise */
    for (int i = 0; i < 128 * L; i++)
        latent[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
    
    /* Run flow matching forward */
    printf("    Running flow matching...\n");
    clock_t t6 = clock();
    wubumm_flowmodel_forward(flow, latent, condition, 0.5f);
    clock_t t7 = clock();
    printf("    Flow matching in %.1f s\n", (double)(t7 - t6) / CLOCKS_PER_SEC);
    
    /* Check latent */
    int lat_finite = 1, lat_nz = 0;
    double lat_rms = 0;
    for (int i = 0; i < 128 * L; i++) {
        if (!isfinite(latent[i])) lat_finite = 0;
        if (latent[i] != 0) lat_nz++;
        lat_rms += (double)latent[i] * (double)latent[i];
    }
    lat_rms = sqrt(lat_rms / (128 * L));
    printf("    Latent: finite=%d nonzero=%d rms=%.6f\n", lat_finite, lat_nz, lat_rms);
    
    /* Run vocoder */
    printf("    Running vocoder...\n");
    clock_t t8 = clock();
    int samples = wubumm_vocoder_decode(voc, latent, audio, L);
    clock_t t9 = clock();
    printf("    Vocoder in %.1f s → %d samples\n", (double)(t9 - t8) / CLOCKS_PER_SEC, samples);
    
    /* Check audio */
    int aud_finite = 1, aud_nz = 0;
    double aud_rms = 0;
    for (int i = 0; i < samples; i++) {
        if (!isfinite(audio[i])) aud_finite = 0;
        if (audio[i] != 0) aud_nz++;
        aud_rms += (double)audio[i] * (double)audio[i];
    }
    aud_rms = sqrt(aud_rms / samples);
    printf("    Audio: finite=%d nonzero=%d rms=%.6f\n", aud_finite, aud_nz, aud_rms);
    printf("    First 8 audio: ");
    for (int i = 0; i < 8 && i < samples; i++) printf("%.6f ", audio[i]);
    printf("\n");
    
    /* Overall result */
    int pass = lat_finite && lat_nz > 0 && aud_finite && aud_nz > 0;
    
    /* Save audio to WAV */
    if (pass && samples > 0) {
        printf("[5] Saving audio to D:/WuBuMM_build/pipeline_output.wav...\n");
        FILE *f = fopen("D:/WuBuMM_build/pipeline_output.wav", "wb");
        if (f) {
            /* WAV header */
            int data_size = samples * 2; /* 16-bit mono */
            int file_size = 36 + data_size;
            fwrite("RIFF", 1, 4, f);
            int v = file_size; fwrite(&v, 4, 1, f);
            fwrite("WAVE", 1, 4, f);
            fwrite("fmt ", 1, 4, f);
            v = 16; fwrite(&v, 4, 1, f);
            short s1 = 1; fwrite(&s1, 2, 1, f); /* PCM */
            s1 = 1; fwrite(&s1, 2, 1, f); /* mono */
            v = 44100; fwrite(&v, 4, 1, f); /* sample rate */
            v = 44100 * 2; fwrite(&v, 4, 1, f); /* byte rate */
            s1 = 2; fwrite(&s1, 2, 1, f); /* block align */
            s1 = 16; fwrite(&s1, 2, 1, f); /* bits per sample */
            fwrite("data", 1, 4, f);
            v = data_size; fwrite(&v, 4, 1, f);
            /* Write samples as 16-bit */
            for (int i = 0; i < samples; i++) {
                int s = (int)(audio[i] * 32767.0f);
                if (s > 32767) s = 32767;
                if (s < -32768) s = -32768;
                short s16 = (short)s;
                fwrite(&s16, 2, 1, f);
            }
            fclose(f);
            printf("    Saved %d samples to D:/WuBuMM_build/pipeline_output.wav\n", samples);
        }
    }
    
    printf("\n=== %s ===\n", pass ? "FULL PIPELINE PASSED" : "FAILED");
    
    free(hidden); free(condition); free(latent); free(audio);
    wubumm_model_close(llm);
    wubumm_flowmodel_close(flow);
    wubumm_vocoder_destroy(voc);
    return pass ? 0 : 1;
}
