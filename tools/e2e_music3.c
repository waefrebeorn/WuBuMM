/*
 * tools/e2e_music3.c — WuBuMM Music3 full E2E (chunked crop/stitch decode).
 *
 * Mirrors the verified MiniMax-Music3 reference synthesis (ServeurpersoCom/
 * minimaxmusic.cpp): the denoised Flow-VAE latent is decoded in 200-frame
 * chunks, each chunk decoded independently, then CROP_LEFT (first chunk) /
 * CROP_RIGHT (last chunk) latent-frames are cropped off each side before
 * stitching. Decoding the whole latent at once misaligns the VAE and yields
 * garbage (the "frame-to-latent timeline is NOT a naive t*441/128" trap).
 *
 * Usage:
 *   e2e_music3 <flowdir> <vocdir> <frames> <steps> <seed> <outwav> [cond.bin]
 *   - cond.bin (optional): precomputed condition hiddens [cond_dim * frames]
 *     channel-major; if absent, unconditional (zeros) is used.
 */
#include "wubumm_flowmodel.h"
#include "wubumm_music3.h"
#include "wubumm_vocoder.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

int wubumm_flowmodel_gpu_available(void);
int wubumm_flowmodel_gpu_upload_weights(wubumm_flowmodel_t *m);

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---- reference synthesis constants (in LATENT-FRAME units) ----
 * The reference chunks by 200 *semantic* frames (= 25 Hz) which is
 * 200 * (44100/25) / 512 ≈ 689 *latent* frames; hop 100 semantic ≈ 345. */
#define CHUNK_LATENT   689
#define CHUNK_HOP_LAT  345
#define OVERLAP_LATENT 172
#define CROP_LEFT      86
#define CROP_RIGHT     (344 - 86)   /* 258 */
#define HOP            512

static float latent_norm(const float *x, int n){ double s=0; for(int i=0;i<n;i++){double v=x[i];s+=v*v;} return (float)sqrt(s/n); }
static int latent_finite(const float *x, int n){ for(int i=0;i<n;i++) if(!isfinite(x[i])) return 0; return 1; }

static void write_wav(const char *path, const float *pcm, int n, int sr) {
    FILE *f = fopen(path, "wb"); if (!f) { fprintf(stderr,"wav open fail %s\n",path); return; }
    int datalen = n * 2; unsigned char H[44];
    memcpy(H,"RIFF",4); unsigned int c=36+datalen; memcpy(H+4,&c,4); memcpy(H+8,"WAVE",4);
    memcpy(H+12,"fmt ",4); unsigned int sc=16; memcpy(H+16,&sc,4);
    unsigned short af=1; memcpy(H+20,&af,2); unsigned short ch=2; memcpy(H+22,&ch,2);
    memcpy(H+24,&sr,4); unsigned int br=(unsigned int)sr*2*2; memcpy(H+28,&br,4);
    unsigned short ba=4; memcpy(H+32,&ba,2); unsigned short bps=16; memcpy(H+34,&bps,2);
    memcpy(H+36,"data",4); memcpy(H+40,&datalen,4);
    fwrite(H,1,44,f);
    for (int i=0;i<n;i++){ float v=fmaxf(-1.f,fminf(1.f,pcm[i])); short s=(short)(v*32767.f);
        fwrite(&s,1,2,f); }
    fclose(f);
}

/* Build chunk start offsets (reference: one chunk if <=CHUNK_LATENT, else
 * step by CHUNK_HOP_LAT). */
static int build_chunks(int n_frames, int *starts, int max_starts){
    int n=0;
    if (n_frames <= CHUNK_LATENT) { if(n<max_starts) starts[n++]=0; return n; }
    for (int s=0; s < n_frames - CHUNK_HOP_LAT; s += CHUNK_HOP_LAT) { if(n<max_starts) starts[n++]=s; }
    return n;
}

int main(int argc, char **argv) {
    const char *wd  = (argc > 1) ? argv[1] : "E:/WuBuMM/build/transformer_weights";
    const char *vwd = (argc > 2) ? argv[2] : "E:/WuBuMM/build/vocoder_weights";
    int T = (argc > 3) ? atoi(argv[3]) : 16;
    int steps = (argc > 4) ? atoi(argv[4]) : 20;
    uint64_t seed = (argc > 5) ? (uint64_t)strtoull(argv[5], NULL, 10) : 12345;
    const char *outpath = (argc > 6) ? argv[6] : "build/e2e_music3.wav";
    const char *condpath = (argc > 7) ? argv[7] : NULL;
    int max_len = T + 1;

    fprintf(stderr, "Loading flow weights from %s ...\n", wd);
    wubumm_flowmodel_t *flow = wubumm_flowmodel_load(wd, max_len);
    if (!flow) { fprintf(stderr, "FAIL: flow load\n"); return 1; }
    int use_gpu = wubumm_flowmodel_gpu_available() && (getenv("WUBUMM_CPU") == NULL);
    if (use_gpu) {
        if (wubumm_flowmodel_gpu_upload_weights(flow) == 0) fprintf(stderr, "GPU weights uploaded\n");
        else { fprintf(stderr, "GPU upload failed -> CPU\n"); use_gpu = 0; }
    }
    if (!use_gpu) fprintf(stderr, "Using CPU flow path\n");

    char dummy = 0;
    wubumm_music3_t *m = wubumm_music3_create(&dummy, flow, max_len);
    if (!m) { fprintf(stderr, "FAIL: music3 create\n"); return 1; }

    wubumm_vocoder_t *voc = wubumm_vocoder_create(vwd, max_len * wubumm_vocoder_total_stride() + 4096);
    if (voc) { wubumm_music3_set_vocoder(m, voc); fprintf(stderr, "vocoder wired (%s)\n", vwd); }
    else fprintf(stderr, "WARN: vocoder load failed (%s)\n", vwd);

    /* optional condition file */
    float *cond = NULL;
    if (condpath) {
        FILE *cf = fopen(condpath,"rb");
        if (cf) { fseek(cf,0,SEEK_END); long sz=ftell(cf); fseek(cf,0,SEEK_SET);
                  cond = malloc(sz); fread(cond,1,sz,cf); fclose(cf);
                  fprintf(stderr,"loaded condition %ld floats from %s\n", sz/4, condpath); }
        else fprintf(stderr, "WARN: cannot open cond %s -> uncond\n", condpath);
    }

    /* ---- denoise full latent (DiT) ---- */
    float *latent = (float *)calloc((size_t)MUSIC3_LATENT_DIM * max_len, sizeof(float));
    int lrc = wubumm_music3_generate_cond(m, "ambient pad", NULL, NULL, steps, 1.0f, seed,
                                          latent, cond, max_len);
    if (lrc != 0) { fprintf(stderr, "=== DENOISE FAILED rc=%d ===\n", lrc);
        free(latent); if(cond)free(cond); wubumm_music3_destroy(m);
        wubumm_flowmodel_close(flow); if(voc)wubumm_vocoder_destroy(voc); return 1; }
    fprintf(stderr, "denoised latent: norm=%.4f finite=%d steps=%d\n",
            latent_norm(latent, MUSIC3_LATENT_DIM*max_len),
            latent_finite(latent, MUSIC3_LATENT_DIM*max_len),
            wubumm_music3_actual_steps(m));

    /* ---- chunked crop/stitch VAE decode (reference algorithm) ---- */
    int chunk_starts[4096];
    int n_chunks = build_chunks(T, chunk_starts, 4096);
    int stride = wubumm_vocoder_total_stride();
    int audio_cap = (T + 2 * OVERLAP_LATENT) * stride * 2 + 16;
    float *audio = (float *)malloc((size_t)audio_cap * sizeof(float));
    int audio_len = 0;
    int half = MUSIC3_LATENT_DIM / 2;

    int *chunk_T = (int *)malloc(sizeof(int)*n_chunks);
    for (int k = 0; k < n_chunks; k++) {
        int start = chunk_starts[k];
        int end = (start + CHUNK_LATENT < T) ? start + CHUNK_LATENT : T;
        int Tlat = end - start;
        chunk_T[k] = Tlat;
        /* channel-major latent slice for this window: [128, Tlat] */
        float *win = (float *)malloc((size_t)MUSIC3_LATENT_DIM * Tlat * sizeof(float));
        for (int c = 0; c < MUSIC3_LATENT_DIM; c++)
            for (int t = 0; t < Tlat; t++)
                win[(size_t)c*Tlat + t] = latent[(size_t)c*max_len + (start + t)];
        /* decode left (first 64 ch) + right (last 64 ch) -> interleaved stereo */
        int cap = Tlat*stride + 64;
        float *mL = malloc(cap*sizeof(float)), *mR = malloc(cap*sizeof(float));
        int nL = wubumm_vocoder_decode(voc, win,            mL, Tlat);
        int nR = wubumm_vocoder_decode(voc, win + (size_t)half*Tlat, mR, Tlat);
        int ns = (nL>0?nL:0);
        /* interleave */
        float *wav = malloc((size_t)ns*2*sizeof(float));
        for (int i=0;i<ns;i++){ wav[2*i]=mL[i]; wav[2*i+1]=mR[i]; }
        /* crop: left for first chunk, right for last chunk, in LATENT frames -> samples */
        int left  = (k == 0) ? 0 : CROP_LEFT * HOP;
        int right = (k + 1 == n_chunks) ? 0 : CROP_RIGHT * HOP;
        int s0 = left, s1 = ns - right;
        if (s1 > s0) {
            int need = (audio_len + (s1 - s0)*2);
            if (need <= audio_cap) {
                for (int i = s0; i < s1; i++) {
                    audio[audio_len++] = wav[2*i];
                    audio[audio_len++] = wav[2*i+1];
                }
            }
        }
        fprintf(stderr, "chunk %d/%d: Tlat=%d win=%d..%d cropL=%d cropR=%d -> %d samples\n",
                k+1, n_chunks, Tlat, start, end, left, right, (s1>s0?(s1-s0)*2:0));
        free(win); free(mL); free(mR); free(wav);
    }
    free(chunk_T);

    if (audio_len > 0) {
        write_wav(outpath, audio, audio_len, wubumm_vocoder_sampling_rate());
        double s=0,mx=0; for(int i=0;i<audio_len;i++){s+=audio[i]*audio[i];if(fabsf(audio[i])>mx)mx=fabsf(audio[i]);}
        fprintf(stderr, "=== AUDIO OK ===\n  wav: %s  samples=%d (%.2fs)  rms=%.4f peak=%.4f\n",
                outpath, audio_len, (float)audio_len/44100.0f/2.0f, sqrt(s/audio_len), mx);
    } else {
        fprintf(stderr, "=== AUDIO BLOCKED ===\n");
    }

    free(latent); free(audio); if(cond)free(cond);
    wubumm_music3_destroy(m);
    wubumm_flowmodel_close(flow);
    if (voc) wubumm_vocoder_destroy(voc);
    return 0;
}
