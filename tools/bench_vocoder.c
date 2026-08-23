/* Quick vocoder benchmark — decode a 64-frame chunk with timing */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>

#include "wubumm_vocoder.h"

int main() {
    const char *voc_dir = "E:/WuBuMM/build/vocoder_weights";
    int chunk_frames = 64;

    printf("Loading vocoder...\n");
    wubumm_vocoder_t *voc = wubumm_vocoder_create(voc_dir, chunk_frames * 512);
    if (!voc) { printf("FAIL\n"); return 1; }

    /* Random latent */
    float *latent = (float*)malloc(128 * chunk_frames * sizeof(float));
    for (int i = 0; i < 128 * chunk_frames; i++)
        latent[i] = (float)(i % 100) / 100.0f - 0.5f;

    float *audio = (float*)malloc(65536 * sizeof(float));

    printf("Decoding %d frames (OMP threads: %d)...\n", chunk_frames, omp_get_max_threads());

    /* Warmup */
    wubumm_vocoder_decode(voc, latent, audio, chunk_frames);

    /* Benchmark */
    int n_iters = 3;
    double t0 = omp_get_wtime();
    for (int i = 0; i < n_iters; i++) {
        wubumm_vocoder_decode(voc, latent, audio, chunk_frames);
    }
    double t1 = omp_get_wtime();
    double avg = (t1 - t0) / n_iters;
    printf("Average: %.3f s per %d-frame chunk\n", avg, chunk_frames);

    /* For 344 frames: need 6 chunks (5x64 + 1x24) */
    double est_total = avg * 5 + avg * 24.0 / 64.0;
    printf("Estimated for 344 frames: %.1f s\n", est_total);

    free(latent); free(audio);
    wubumm_vocoder_destroy(voc);
    return 0;
}
