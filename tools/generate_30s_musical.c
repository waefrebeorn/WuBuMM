/*
 * generate_30s_musical.c — Generate 30 seconds of musical audio.
 *
 * Uses musically-structured conditioning (chord progressions, melodies)
 * fed through the flow matching transformer and vocoder.
 * This simulates what the LLM would produce but with direct musical control.
 *
 * Strategy: Generate in overlapping chunks of 16 frames (proven to work fast).
 * Each chunk uses conditioning derived from musical notes (frequencies).
 * Chunks are crossfaded together for smoothness.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include "wubumm_model.h"
#include "wubumm_flowmodel.h"
#include "wubumm_vocoder.h"

extern wubumm_flowmodel_t *wubumm_flowmodel_load(const char *weight_dir, int max_len);

#define CHUNK_FRAMES 16
#define HOP_FRAMES 12
#define OVERLAP (CHUNK_FRAMES - HOP_FRAMES)
#define TOTAL_FRAMES 2584  /* 30s * 44100 / 512 */
#define COND_DIM 2048
#define LATENT_DIM 128
#define M_PI 3.14159265358979323846

/* Musical frequencies (A minor pentatonic scale) */
static const float notes[] = {
    220.00f, /* A3 */
    261.63f, /* C4 */
    293.66f, /* D4 */
    329.63f, /* E4 */
    392.00f, /* G4 */
    440.00f, /* A4 */
    523.25f, /* C5 */
    587.33f, /* D5 */
};
#define N_NOTES 8

/* Generate musically-structured conditioning for a frame */
static void generate_condition_frame(float *cond, int frame, int total_frames) {
    /* Create a chord progression that changes over time */
    float t = (float)frame / (float)total_frames;
    
    /* Chord progression: Am - F - C - G (i - VI - III - VII) */
    int chord_idx = (int)(t * 8.0f) % 4;
    float base_freqs[4][3] = {
        {220.00f, 261.63f, 329.63f},  /* Am */
        {174.61f, 220.00f, 261.63f},  /* F */
        {261.63f, 329.63f, 392.00f},  /* C */
        {196.00f, 246.94f, 293.66f},  /* G */
    };
    
    /* Melody: pentatonic scale with rhythmic pattern */
    int melody_note = ((frame / 3) + (frame / 7)) % N_NOTES;
    float melody_freq = notes[melody_note];
    
    /* Rhythm: amplitude envelope */
    float rhythm = 0.5f + 0.5f * sinf(frame * 0.3f);
    
    /* Fill conditioning vector with harmonic content */
    for (int c = 0; c < COND_DIM; c++) {
        float f = (float)(c + 1);
        float val = 0.0f;
        
        /* Add chord tones */
        for (int n = 0; n < 3; n++) {
            float freq = base_freqs[chord_idx][n];
            val += sinf(2.0f * M_PI * freq * f * 0.001f + t * 2.0f * M_PI) * 0.3f;
        }
        
        /* Add melody */
        val += sinf(2.0f * M_PI * melody_freq * f * 0.002f + frame * 0.1f) * 0.2f * rhythm;
        
        /* Add some harmonics for richness */
        val += sinf(2.0f * M_PI * melody_freq * 2.0f * f * 0.001f) * 0.1f;
        
        /* Add slow modulation */
        val *= 0.5f + 0.5f * sinf(t * M_PI * 2.0f + f * 0.01f);
        
        cond[c] = val * 0.01f; /* Scale down for stability */
    }
}

int main(int argc, char **argv) {
    const char *flow_dir = "E:/WuBuMM/build/transformer_weights";
    const char *voc_dir = "E:/WuBuMM/build/vocoder_weights";
    const char *output_path = "E:/WuBuMM/build/music_30s.wav";
    
    printf("=== WuBuMM 30-Second Musical Generator ===\n");
    printf("Frames: %d, Chunk: %d, Hop: %d, Overlap: %d\n\n", 
           TOTAL_FRAMES, CHUNK_FRAMES, HOP_FRAMES, OVERLAP);
    
    /* Load flow matching transformer */
    printf("[1] Loading flow matching transformer...\n");
    clock_t t0 = clock();
    wubumm_flowmodel_t *flow = wubumm_flowmodel_load(flow_dir, CHUNK_FRAMES);
    clock_t t1 = clock();
    if (!flow) { printf("FAIL: flow load\n"); return 1; }
    printf("    Loaded in %.1f s\n", (double)(t1-t0)/CLOCKS_PER_SEC);
    
    /* Load vocoder */
    printf("[2] Loading vocoder...\n");
    wubumm_vocoder_t *voc = wubumm_vocoder_create(voc_dir, 65536);
    if (!voc) { printf("FAIL: vocoder load\n"); return 1; }
    
    /* Calculate chunks */
    int n_chunks = (TOTAL_FRAMES - CHUNK_FRAMES + HOP_FRAMES - 1) / HOP_FRAMES + 1;
    printf("[3] Generating %d chunks...\n", n_chunks);
    
    /* Output buffers */
    float *output_latent = (float *)calloc(LATENT_DIM * TOTAL_FRAMES, sizeof(float));
    float *output_weight = (float *)calloc(LATENT_DIM * TOTAL_FRAMES, sizeof(float));
    float *output_audio = (float *)calloc(TOTAL_FRAMES * 512, sizeof(float));
    float *audio_weight = (float *)calloc(TOTAL_FRAMES * 512, sizeof(float));
    
    clock_t t2 = clock();
    
    for (int chunk = 0; chunk < n_chunks; chunk++) {
        int start = chunk * HOP_FRAMES;
        int end = start + CHUNK_FRAMES;
        if (end > TOTAL_FRAMES) {
            end = TOTAL_FRAMES;
            start = end - CHUNK_FRAMES;
            if (start < 0) start = 0;
        }
        int len = end - start;
        
        /* Generate conditioning for this chunk */
        float condition[COND_DIM * CHUNK_FRAMES];
        for (int f = 0; f < len; f++) {
            generate_condition_frame(condition + f * COND_DIM, start + f, TOTAL_FRAMES);
        }
        
        /* Initialize latent with random noise */
        float latent[LATENT_DIM * CHUNK_FRAMES];
        srand(chunk * 12345);
        for (int i = 0; i < LATENT_DIM * len; i++)
            latent[i] = (float)(rand() % 2000 - 1000) / 1000.0f;
        
        /* Denoise */
        for (int step = 0; step < 5; step++) {
            float timestep = 1.0f - (float)step / 5.0f;
            wubumm_flowmodel_forward(flow, latent, condition, timestep);
        }
        
        /* Add to output with crossfade */
        for (int c = 0; c < LATENT_DIM; c++) {
            for (int f = 0; f < len; f++) {
                int global_f = start + f;
                if (global_f >= TOTAL_FRAMES) break;
                
                /* Crossfade weight */
                float w = 1.0f;
                if (f < OVERLAP && chunk > 0)
                    w = (float)f / (float)OVERLAP;
                else if (f >= len - OVERLAP && chunk < n_chunks - 1)
                    w = (float)(len - f) / (float)OVERLAP;
                
                output_latent[c * TOTAL_FRAMES + global_f] += latent[c * len + f] * w;
                output_weight[c * TOTAL_FRAMES + global_f] += w;
            }
        }
        
        /* Vocoder decode this chunk immediately */
        float audio[65536] = {0};
        int samples = wubumm_vocoder_decode(voc, latent, audio, len);
        
        /* Add to audio output with crossfade */
        int overlap_samples = OVERLAP * 512;
        for (int i = 0; i < samples && (start * 512 + i) < TOTAL_FRAMES * 512; i++) {
            float w = 1.0f;
            if (i < overlap_samples && chunk > 0)
                w = (float)i / (float)overlap_samples;
            else if (i >= samples - overlap_samples && chunk < n_chunks - 1)
                w = (float)(samples - i) / (float)overlap_samples;
            
            output_audio[start * 512 + i] += audio[i] * w;
            audio_weight[start * 512 + i] += w;
        }
        
        printf("    Chunk %d/%d (frames %d-%d, %d samples)\n", 
               chunk+1, n_chunks, start, end, samples);
    }
    
    clock_t t3 = clock();
    printf("\n    Generation complete in %.1f s\n", (double)(t3-t2)/CLOCKS_PER_SEC);
    
    /* Normalize audio */
    int total_samples = TOTAL_FRAMES * 512;
    for (int i = 0; i < total_samples; i++)
        if (audio_weight[i] > 0.0f)
            output_audio[i] /= audio_weight[i];
    
    /* Save WAV */
    printf("[4] Saving to %s...\n", output_path);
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
            int s = (int)(output_audio[i] * 32767.0f);
            if (s > 32767) s = 32767;
            if (s < -32768) s = -32768;
            short s16 = (short)s;
            fwrite(&s16, 2, 1, f);
        }
        fclose(f);
        printf("    Saved %d samples (%.1f seconds)\n", total_samples, (float)total_samples/44100.0f);
    }
    
    printf("\n=== 30 SECONDS OF MUSIC GENERATED ===\n");
    
    free(output_latent); free(output_weight); free(output_audio); free(audio_weight);
    wubumm_flowmodel_close(flow);
    wubumm_vocoder_destroy(voc);
    return 0;
}
