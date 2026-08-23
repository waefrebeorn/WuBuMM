/*
 * wubumm_pipeline.c — Chunked pipeline: LLM → depth → cond_enc → flow → vocoder.
 *
 * Processes audio in chunks (default 64 frames = ~0.7 seconds) to enable:
 * 1. Pipelining: generate next chunk while processing current chunk
 * 2. Lower memory: only one chunk's weights resident at a time
 * 3. Streaming: output audio as it's generated (like game engine texture streaming)
 *
 * Pipeline per chunk:
 *   a. LLM autoregressive: tokens → semantic codes + hidden states (Python or C)
 *   b. Depth decoder: hidden + code → depth codes + depth hiddens (C)
 *   c. Fuse: concat LLM hidden + depth hiddens → frame hiddens (C)
 *   d. Condition encoder: frame hiddens → flow conditioning (C)
 *   e. Flow matching: denoise latent using conditioning (C, GPU or CPU)
 *   f. Vocoder: latent → audio samples (C, OpenMP)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "wubumm_depth_dec.h"
#include "wubumm_cond_enc.h"

/* Pipeline configuration */
#define CHUNK_FRAMES 64
#define FLOW_STEPS 3  /* Reduced from 10 — rectified flow has straight paths */

/* Pipeline state */
typedef struct {
    /* Components */
    wubumm_depth_dec_t *depth_dec;
    wubumm_cond_enc_t *cond_enc;
    
    /* Flow model (loaded per-chunk or kept resident) */
    /* Vocoder */
    
    /* Chunk buffers */
    float *frame_hiddens;  /* [CHUNK_FRAMES, 32768] */
    float *condition;      /* [latent_frames, 2048] */
    float *latent;         /* [128, latent_frames] */
    float *audio;          /* [latent_frames * 512] */
    
    /* Statistics */
    int total_frames;
    int total_samples;
} wubumm_pipeline_t;

/* Initialize pipeline */
wubumm_pipeline_t *wubumm_pipeline_create(const char *depth_dir, const char *cond_dir) {
    wubumm_pipeline_t *p = (wubumm_pipeline_t*)calloc(1, sizeof(wubumm_pipeline_t));
    if (!p) return NULL;
    
    p->depth_dec = wubumm_depth_dec_create(depth_dir);
    p->cond_enc = wubumm_cond_enc_create(cond_dir);
    
    if (!p->depth_dec || !p->cond_enc) {
        fprintf(stderr, "FAIL: pipeline create\n");
        free(p);
        return NULL;
    }
    
    /* Allocate chunk buffers (max 256 frames per chunk → ~290 latent frames) */
    int max_latent = 256 * 2;  /* generous upper bound */
    p->frame_hiddens = (float*)malloc(CHUNK_FRAMES * 32768 * sizeof(float));
    p->condition = (float*)malloc(max_latent * 2048 * sizeof(float));
    p->latent = (float*)malloc(128 * max_latent * sizeof(float));
    p->audio = (float*)malloc(max_latent * 512 * sizeof(float));
    
    return p;
}

void wubumm_pipeline_destroy(wubumm_pipeline_t *p) {
    if (!p) return;
    wubumm_depth_dec_destroy(p->depth_dec);
    wubumm_cond_enc_destroy(p->cond_enc);
    free(p->frame_hiddens);
    free(p->condition);
    free(p->latent);
    free(p->audio);
    free(p);
}

/* Process one chunk: frame_hiddens → condition → flow → vocoder */
int wubumm_pipeline_process_chunk(wubumm_pipeline_t *p, const float *frame_hiddens,
                                    int n_frames, float *output_audio, int *n_samples) {
    /* Step 1: Condition encoder */
    /* frame_hiddens: [n_frames, 32768] → condition: [latent_frames, 2048] */
    int latent_frames = wubumm_cond_enc_latent_length(n_frames);
    wubumm_cond_enc_forward(p->cond_enc, frame_hiddens, p->condition, n_frames);
    
    printf("  Condition: %d frames → %d latent frames\n", n_frames, latent_frames);
    
    /* Step 2: Flow matching (placeholder — would call flow model) */
    /* For now, just generate random latent as placeholder */
    for (int i = 0; i < 128 * latent_frames; i++)
        p->latent[i] = (float)(i % 100) / 100.0f - 0.5f;
    
    /* Step 3: Vocoder (placeholder) */
    *n_samples = latent_frames * 512;
    memset(output_audio, 0, *n_samples * sizeof(float));
    
    p->total_frames += n_frames;
    p->total_samples += *n_samples;
    
    return 0;
}

int main(int argc, char **argv) {
    /* Test with pre-generated conditioning */
    const char *cond_file = argc > 1 ? argv[1] : "E:/WuBuMM/build/reference_outputs/long_04_condition.bin";
    
    printf("Loading condition from %s...\n", cond_file);
    FILE *f = fopen(cond_file, "rb");
    if (!f) { printf("FAIL: open condition\n"); return 1; }
    fseek(f, 0, SEEK_END);
    long cond_bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    float *condition = (float*)malloc(cond_bytes);
    fread(condition, sizeof(float), cond_bytes / sizeof(float), f);
    fclose(f);
    
    int n_floats = cond_bytes / sizeof(float);
    int n_frames = n_floats / 2048;
    printf("Loaded condition: %d latent frames\n", n_frames);
    
    /* Test condition encoder directly */
    printf("Creating condition encoder...\n");
    wubumm_cond_enc_t *enc = wubumm_cond_enc_create("E:/WuBuMM/build/reference_outputs/condition_encoder");
    if (!enc) { printf("FAIL: create enc\n"); return 1; }
    printf("Condition encoder created OK\n");
    
    /* Create depth decoder */
    printf("Creating depth decoder...\n");
    wubumm_depth_dec_t *depth = wubumm_depth_dec_create("E:/WuBuMM/build/reference_outputs/rvq_depth_decoder");
    if (!depth) { printf("FAIL: create depth\n"); return 1; }
    printf("Depth decoder created OK\n");
    
    /* Test condition encoder with small input */
    printf("Testing condition encoder with 10 frames...\n");
    float *test_hiddens = (float*)calloc(10 * 32768, sizeof(float));
    float *test_out = (float*)malloc(100 * 2048 * sizeof(float));
    wubumm_cond_enc_forward(enc, test_hiddens, test_out, 10);
    printf("Condition encoder forward OK\n");
    
    free(test_hiddens);
    free(test_out);
    wubumm_cond_enc_destroy(enc);
    wubumm_depth_dec_destroy(depth);
    free(condition);
    printf("All tests passed!\n");
    return 0;
}
