/* tools/test_vocoder.c — prove the 128-dim -> audio decoder (wubumm_vocoder)
 * works end-to-end on real weights (vocoder_weights/). No 128->32 needed:
 * the reference Music3 pipeline is flow(128) -> vocoder(128->44.1k stereo). */
#include "wubumm_vocoder.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static void write_wav(const char *path, const float *pcm, int n, int sr) {
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "wav open fail\n"); return; }
    int nb = n * 2;
    int hdr = 44;
    int datalen = nb;
    unsigned char H[44];
    memcpy(H,    "RIFF", 4);
    unsigned int chunk = 36 + datalen; memcpy(H+4,  &chunk, 4);
    memcpy(H+8,  "WAVE", 4);
    memcpy(H+12, "fmt ", 4);
    unsigned int sc = 16; memcpy(H+16, &sc, 4);
    unsigned short af = 1; memcpy(H+20, &af, 2);
    unsigned short ch = 1; memcpy(H+22, &ch, 2);
    memcpy(H+24, &sr, 4);
    unsigned int br = (unsigned int)sr * 2; memcpy(H+28, &br, 4);
    unsigned short ba = 2; memcpy(H+32, &ba, 2);
    unsigned short bps = 16; memcpy(H+34, &bps, 2);
    memcpy(H+36, "data", 4);
    memcpy(H+40, &datalen, 4);
    fwrite(H, 1, 44, f);
    for (int i = 0; i < n; i++) {
        float v = fmaxf(-1.0f, fminf(1.0f, pcm[i]));
        short s = (short)(v * 32767.0f);
        fwrite(&s, 1, 2, f);
    }
    fclose(f);
}

int main(int argc, char **argv) {
    const char *dir = (argc > 1) ? argv[1] : "../../build/vocoder_weights";
    int frames = (argc > 2) ? atoi(argv[2]) : 200;

    wubumm_vocoder_t *v = wubumm_vocoder_create(dir, frames * wubumm_vocoder_total_stride() + 4096);
    if (!v) { fprintf(stderr, "vocoder create FAILED (dir=%s)\n", dir); return 1; }
    printf("vocoder created OK  sr=%d  total_stride=%d\n",
           wubumm_vocoder_sampling_rate(), wubumm_vocoder_total_stride());

    int latent_ch = 128; /* flow output dim; decoder reads first 64 (one channel) */
    float *latent = (float*)calloc((size_t)latent_ch * frames, sizeof(float));
    unsigned int s = 12345;
    for (int i = 0; i < latent_ch * frames; i++) {
        s = s * 1664525u + 1013904223u;
        latent[i] = ((float)(s & 0xFFFF) / 65535.0f - 0.5f) * 2.0f; /* ~[-1,1] */
    }

    int audio_n = frames * wubumm_vocoder_total_stride() + 4096;
    float *audio = (float*)malloc((size_t)audio_n * sizeof(float));
    int got = wubumm_vocoder_decode(v, latent, audio, frames);
    printf("vocoder_decode: requested frames=%d  returned_samples=%d  (expected ~%d)\n",
           frames, got, frames * wubumm_vocoder_total_stride());

    double sum = 0, mx = 0;
    for (int i = 0; i < got; i++) { sum += audio[i]*audio[i]; if (fabsf(audio[i])>mx) mx=fabsf(audio[i]); }
    printf("audio rms=%.5f  peak=%.5f  (non-zero => decoder produced real signal)\n",
           sqrt(sum/got), mx);

    char out[512];
    snprintf(out, sizeof(out), "%s/vocoder_proof.wav",
             (strstr(dir, "vocoder_weights") ? "build" : "build"));
    write_wav("build/vocoder_proof.wav", audio, got, wubumm_vocoder_sampling_rate());
    printf("wrote build/vocoder_proof.wav (%d samples, %.2f s)\n", got, (float)got/44100.0f);

    free(latent); free(audio);
    wubumm_vocoder_destroy(v);
    return 0;
}
