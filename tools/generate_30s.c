/*
 * generate_30s.c — Generate 30 seconds of music using the full C11 pipeline.
 *
 * Strategy:
 * 1. Generate LLM hidden states for ~2600 frames (simulated for now)
 * 2. Project to conditioning [2048, 2600]
 * 3. Flow matching denoise in overlapping chunks of 64 frames
 * 4. Vocoder decode each chunk to audio
 * 5. Concatenate and save as WAV
 *
 * For this demo, we use random conditioning (simulating LLM output).
 * The full pipeline with LLM token generation would require the autoregressive
 * LLM loop which is slow on CPU (~2s/token * 750 tokens = 25 minutes).
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include "wubumm_model.h"
#include "wubumm_flowmodel.h"
#include "wubumm_vocoder.h"

extern wubumm_model_t *wubumm_model_load(const char *weight_dir, int max_ctx);
extern wubumm_flowmodel_t *wubumm_flowmodel_load(const char *weight_dir, int max_len);

#define CHUNK_SIZE 64
#define HOP_SIZE 56  /* overlap = CHUNK_SIZE - HOP_SIZE = 8 */
#define NUM_STEPS 10 /* denoising steps */
#define TOTAL_FRAMES 2584 /* 30 seconds * 44100 / 512 */

static void generate_condition(float *condition, int frames, unsigned seed) {
    /* Simulate LLM hidden states projected to [2048, frames] */
    /* In production, this comes from the LLM autoregressive loop */
    srand(seed);
    for (int i = 0; i < 2048 * frames; i++) {
        condition[i] = (float)(rand() % 2000 - 1000) / 5000.0f;
    }
}

int main(int argc, char **argv) {
    const char *flow_dir = argc > 1 ? argv[1] : "E:/WuBuMM/build/transformer_weights";
    const char *voc_dir = argc > 2 ? argv[2] : "E:/WuBuMM/build/vocoder_weights";
    const char *output_path = argc > 3 ? argv[3] : "E:/WuBuMM/build/music_30s.wav";
    
    printf("=== WuBuMM 30-Second Music Generator ===\n");
    printf("Target: %d frames (30s @ 44.1kHz)\n", TOTAL_FRAMES);
    printf("Chunk size: %d, Hop: %d, Overlap: %d\n", CHUNK_SIZE, HOP_SIZE, CHUNK_SIZE - HOP_SIZE);
    printf("Denoising steps: %d\n\n", NUM_STEPS);
    
    /* Load flow matching transformer (max_len = CHUNK_SIZE) */
    printf("[1] Loading flow matching transformer...\n");
    clock_t t0 = clock();
    wubumm_flowmodel_t *flow = wubumm_flowmodel_load(flow_dir, CHUNK_SIZE);
    clock_t t1 = clock();
    if (!flow) { printf("FAIL: flow load\n"); return 1; }
    printf("    Loaded in %.1f s\n", (double)(t1-t0)/CLOCKS_PER_SEC);
    
    /* Load vocoder */
    printf("[2] Loading vocoder...\n");
    clock_t t2 = clock();
    wubumm_vocoder_t *voc = wubumm_vocoder_create(voc_dir, 65536);
    clock_t t3 = clock();
    if (!voc) { printf("FAIL: vocoder load\n"); return 1; }
    printf("    Loaded in %.1f s\n", (double)(t3-t2)/CLOCKS_PER_SEC);
    
    /* Generate conditioning */
    printf("[3] Generating conditioning...\n");
    float *condition = (float *)calloc(2048 * TOTAL_FRAMES, sizeof(float));
    float *latent = (float *)calloc(128 * TOTAL_FRAMES, sizeof(float));
    generate_condition(condition, TOTAL_FRAMES, 42);
    
    /* Initialize latent with random noise */
    srand(123);
    for (int i = 0; i < 128 * TOTAL_FRAMES; i++)
        latent[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
    
    /* Flow matching denoise in chunks */
    printf("[4] Denoising in chunks (%d steps each)...\n", NUM_STEPS);
    int n_chunks = (TOTAL_FRAMES - CHUNK_SIZE) / HOP_SIZE + 1;
    printf("    %d chunks to process\n", n_chunks);
    
    /* Weight buffer for overlapping chunks */
    float *weight = (float *)calloc(128 * TOTAL_FRAMES, sizeof(float));
    float *output_latent = (float *)calloc(128 * TOTAL_FRAMES, sizeof(float));
    
    clock_t t4 = clock();
    
    for (int chunk = 0; chunk < n_chunks; chunk++) {
        int start = chunk * HOP_SIZE;
        int end = start + CHUNK_SIZE;
        if (end > TOTAL_FRAMES) {
            end = TOTAL_FRAMES;
            start = end - CHUNK_SIZE;
            if (start < 0) start = 0;
        }
        int len = end - start;
        
        /* Extract chunk */
        float *chunk_latent = (float *)malloc(128 * CHUNK_SIZE * sizeof(float));
        float *chunk_cond = (float *)malloc(2048 * CHUNK_SIZE * sizeof(float));
        
        for (int c = 0; c < 128; c++)
            for (int t = 0; t < len; t++)
                chunk_latent[c * len + t] = latent[c * TOTAL_FRAMES + start + t];
        for (int c = 0; c < 2048; c++)
            for (int t = 0; t < len; t++)
                chunk_cond[c * len + t] = condition[c * TOTAL_FRAMES + start + t];
        
        /* Denoise this chunk */
        for (int step = 0; step < NUM_STEPS; step++) {
            float timestep = 1.0f - (float)step / (float)NUM_STEPS;
            wubumm_flowmodel_forward(flow, chunk_latent, chunk_cond, timestep);
        }
        
        /* Add to output with crossfade weighting */
        for (int c = 0; c < 128; c++) {
            for (int t = 0; t < len; t++) {
                int global_t = start + t;
                if (global_t >= TOTAL_FRAMES) break;
                
                /* Simple triangular weight for crossfade */
                float w = 1.0f;
                int overlap = CHUNK_SIZE - HOP_SIZE;
                if (t < overlap && chunk > 0)
                    w = (float)t / (float)overlap;
                else if (t > len - overlap && chunk < n_chunks - 1)
                    w = (float)(len - t) / (float)overlap;
                
                output_latent[c * TOTAL_FRAMES + global_t] += chunk_latent[c * len + t] * w;
                weight[c * TOTAL_FRAMES + global_t] += w;
            }
        }
        
        free(chunk_latent);
        free(chunk_cond);
        
        if (chunk % 10 == 0)
            printf("    Chunk %d/%d (frames %d-%d)\n", chunk+1, n_chunks, start, end);
    }
    
    /* Normalize by weight */
    for (int i = 0; i < 128 * TOTAL_FRAMES; i++)
        if (weight[i] > 0.0f)
            output_latent[i] /= weight[i];
    
    clock_t t5 = clock();
    printf("    Denoising complete in %.1f s\n", (double)(t5-t4)/CLOCKS_PER_SEC);
    
    /* Vocoder decode in chunks */
    printf("[5] Decoding vocoder...\n");
    int total_samples = TOTAL_FRAMES * 512;
    float *audio = (float *)calloc(total_samples, sizeof(float));
    float *audio_weight = (float *)calloc(total_samples, sizeof(float));
    
    clock_t t6 = clock();
    
    int voc_chunk = 64; /* frames per vocoder call */
    for (int start = 0; start < TOTAL_FRAMES; start += voc_chunk) {
        int len = voc_chunk;
        if (start + len > TOTAL_FRAMES) len = TOTAL_FRAMES - start;
        
        float *chunk_latent = (float *)malloc(128 * len * sizeof(float));
        for (int c = 0; c < 128; c++)
            for (int t = 0; t < len; t++)
                chunk_latent[c * len + t] = output_latent[c * TOTAL_FRAMES + start + t];
        
        float chunk_audio[65536] = {0};
        int samples = wubumm_vocoder_decode(voc, chunk_latent, chunk_audio, len);
        
        /* Crossfade overlap */
        int overlap = 128; /* samples */
        for (int i = 0; i < samples && (start * 512 + i) < total_samples; i++) {
            float w = 1.0f;
            if (i < overlap && start > 0)
                w = (float)i / (float)overlap;
            audio[start * 512 + i] += chunk_audio[i] * w;
            audio_weight[start * 512 + i] += w;
        }
        
        free(chunk_latent);
    }
    
    /* Normalize */
    for (int i = 0; i < total_samples; i++)
        if (audio_weight[i] > 0.0f)
            audio[i] /= audio_weight[i];
    
    clock_t t7 = clock();
    printf("    Vocoder complete in %.1f s\n", (double)(t7-t6)/CLOCKS_PER_SEC);
    
    /* Save WAV */
    printf("[6] Saving to %s...\n", output_path);
    FILE *f = fopen(output_path, "wb");
    if (f) {
        int data_size = total_samples * 2;
        int file_size = 36 + data_size;
        fwrite("RIFF", 1, 4, f);
        int v = file_size; fwrite(&v, 4, 1, f);
        fwrite("WAVE", 1, 4, f);
        fwrite("fmt ", 1, 4, f);
        v = 16; fwrite(&v, 4, 1, f);
        short s1 = 1; fwrite(&s1, 2, 1, f);
        s1 = 1; fwrite(&s1, 2, 1, f);
        v = 44100; fwrite(&v, 4, 1, f);
        v = 44100 * 2; fwrite(&v, 4, 1, f);
        s1 = 2; fwrite(&s1, 2, 1, f);
        s1 = 16; fwrite(&s1, 2, 1, f);
        fwrite("data", 1, 4, f);
        v = data_size; fwrite(&v, 4, 1, f);
        for (int i = 0; i < total_samples; i++) {
            int s = (int)(audio[i] * 32767.0f);
            if (s > 32767) s = 32767;
            if (s < -32768) s = -32768;
            short s16 = (short)s;
            fwrite(&s16, 2, 1, f);
        }
        fclose(f);
        printf("    Saved %d samples (%.1f seconds)\n", total_samples, (float)total_samples/44100.0f);
    }
    
    printf("\n=== 30 SECONDS OF MUSIC GENERATED ===\n");
    
    free(condition); free(latent); free(weight); free(output_latent);
    free(audio); free(audio_weight);
    wubumm_flowmodel_close(flow);
    wubumm_vocoder_destroy(voc);
    return 0;
}
