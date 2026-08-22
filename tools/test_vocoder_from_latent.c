/* test_vocoder_from_latent.c — Run vocoder on latent from file */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_vocoder.h"

int main(int argc, char **argv) {
    const char *voc_dir = argc > 1 ? argv[1] : "D:/WuBuMM_build/vocoder_weights";
    const char *latent_file = argc > 2 ? argv[2] : "D:/WuBuMM_build/test_latent.bin";
    int n_frames = argc > 3 ? atoi(argv[3]) : 16;

    printf("=== Vocoder from File ===\n");

    /* Load latent */
    FILE *f = fopen(latent_file, "rb");
    if (!f) { printf("FAIL: open %s\n", latent_file); return 1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    int n = sz / sizeof(float);
    float *latent = malloc(sz);
    fread(latent, 1, sz, f);
    fclose(f);
    printf("Loaded %d floats (%d frames)\n", n, n / 128);

    /* Use actual frame count */
    int actual_frames = n / 128;
    int total_samples = actual_frames * 512;

    /* Create vocoder */
    wubumm_vocoder_t *voc = wubumm_vocoder_create(voc_dir, total_samples);
    if (!voc) { printf("FAIL: vocoder\n"); return 1; }

    float *audio = calloc(total_samples, sizeof(float));

    fprintf(stderr, "DEBUG: calling vocoder_decode(%d frames)...\n", actual_frames);
    fflush(stderr);
    int samples = wubumm_vocoder_decode(voc, latent, audio, actual_frames);
    fprintf(stderr, "DEBUG: returned %d samples\n", samples);

    /* Check */
    int finite = 1; double rms = 0;
    for (int i = 0; i < samples; i++) {
        if (!isfinite(audio[i])) finite = 0;
        rms += (double)audio[i]*audio[i];
    }
    rms = sqrt(rms/samples);
    printf("Output: finite=%d rms=%.6f samples=%d\n", finite, rms, samples);

    /* Save */
    FILE *out = fopen("D:/WuBuMM_build/test_vocoder_output.wav", "wb");
    if (out) {
        int ds = samples*2, fs = 36+ds;
        fwrite("RIFF",1,4,out); int v=fs; fwrite(&v,4,1,out);
        fwrite("WAVE",1,4,out); fwrite("fmt ",1,4,out); v=16; fwrite(&v,4,1,out);
        short s=1; fwrite(&s,2,1,out); s=1; fwrite(&s,2,1,out);
        v=44100; fwrite(&v,4,1,out); v=44100*2; fwrite(&v,4,1,out);
        s=2; fwrite(&s,2,1,out); s=16; fwrite(&s,2,1,out);
        fwrite("data",1,4,out); v=ds; fwrite(&v,4,1,out);
        for (int i=0;i<samples;i++){
            int si=(int)(audio[i]*32767.0f);
            if(si>32767)si=32767; if(si<-32768)si=-32768;
            short s16=(short)si; fwrite(&s16,2,1,out);
        }
        fclose(out);
        printf("Saved test_vocoder_output.wav\n");
    }

    free(latent); free(audio);
    wubumm_vocoder_destroy(voc);
    printf("=== DONE ===\n");
    return 0;
}
