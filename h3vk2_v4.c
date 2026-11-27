/*
 * h3vk2_v4.c - Optimized version with chunked weight loading
 * Loads weights in chunks of 5 blocks (7.7GB) to fit in RAM
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define H 5376
#define IH 7168
#define FD 14336
#define LAYERS 50
#define TE 8
#define ADALN_SZ 32268

/* Chunk size: 5 blocks */
#define CHUNK_SIZE 5

int main() {
    /* ... existing code ... */
    
    /* Pre-load weights in chunks */
    for (int chunk_start = 0; chunk_start < LAYERS; chunk_start += CHUNK_SIZE) {
        int chunk_end = chunk_start + CHUNK_SIZE;
        if (chunk_end > LAYERS) chunk_end = LAYERS;
        
        fprintf(stderr, "  Loading blocks %d-%d to RAM...\n", chunk_start, chunk_end-1); fflush(stderr);
        
        /* Allocate RAM for this chunk */
        int8_t *tmp_i8 = (int8_t*)malloc(CHUNK_SIZE * IH * H * sizeof(int8_t));
        float *tmp_f32 = (float*)malloc(CHUNK_SIZE * IH * H * sizeof(float));
        float *dequant_buf = (float*)malloc(CHUNK_SIZE * IH * H * sizeof(float));
        
        for (int bl = chunk_start; bl < chunk_end; bl++) {
            char name[128];
            snprintf(wname, 128, "block_%d_q.i8", bl);
            load_i8(dir, wname, tmp_i8, wq_sz);
            snprintf(wname, 128, "block_%d_q.scale", bl);
            load_f32(dir, wname, tmp_f32, IH);
            for (int64_t i = 0; i < wq_sz; i++) dequant_buf[i] = (float)(int32_t)tmp_i8[i] * tmp_f32[i / H];
            wubumm_vk_buf_upload(vk, bq, dequant_buf, wq_sz * sizeof(float));
            
            /* Repeat for other weights... */
        }
        free(tmp_i8); free(tmp_f32); free(dequant_buf);
    }
    
    /* ... rest of main ... */
}