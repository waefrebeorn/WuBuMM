/* vocoder_c_block.c — C11 consumer for the Flow-VAE vocoder decoder parity harness.
 * Loads build/vocoder_weights via wubumm_vocoder_create, decodes the same latent
 * the Python ref (tools/vocoder_ref_decode.py) used, cosine-compares to audio.bin. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_vocoder.h"

static float *load_bin(const char *name, long n) {
    FILE *f = fopen(name, "rb");
    if (!f) { fprintf(stderr, "LOAD FAIL %s\n", name); exit(2); }
    float *b = (float*)malloc(n * sizeof(float));
    if (fread(b, sizeof(float), n, f) != (size_t)n) { fprintf(stderr, "READ FAIL %s\n", name); exit(2); }
    fclose(f);
    return b;
}

static float cosine(const float *a, const float *b, long n) {
    double d=0, na=0, nb=0;
    for (long i=0;i<n;i++){ d+=(double)a[i]*b[i]; na+=(double)a[i]*a[i]; nb+=(double)b[i]*b[i]; }
    return (float)(d / (sqrt(na)*sqrt(nb) + 1e-12));
}

int main(void) {
    const int T = 8;
    const int LATENT_CH = 128;
    const char *WD = "E:/WuBuMM/build/vocoder_weights";

    /* Same latent the Python ref used (saved via np.save -> read raw 128*T floats) */
    float *latent = load_bin("build/vocoderref/latent.bin", (long)LATENT_CH * T);

    wubumm_vocoder_t *v = wubumm_vocoder_create(WD, 44100);
    if (!v) { fprintf(stderr, "create FAIL\n"); return 1; }

    int max_samples = 44100;
    float *audio = (float*)calloc(max_samples, sizeof(float));
    int n_samples = wubumm_vocoder_decode(v, latent, audio, T);
    if (n_samples <= 0) { fprintf(stderr, "decode FAIL\n"); return 1; }
    printf("C decoded: %d samples\n", n_samples);

    /* Reference audio (mono, [1, Tout]) */
    FILE *rf = fopen("build/vocoderref/audio.bin", "rb");
    if (!rf) { fprintf(stderr, "ref FAIL\n"); return 1; }
    fseek(rf, 0, SEEK_END); long rsz = ftell(rf); fseek(rf, 0, SEEK_SET);
    long n_ref = rsz / sizeof(float);
    float *ref = (float*)malloc(rsz);
    fread(ref, sizeof(float), n_ref, rf);
    fclose(rf);

    long n_cmp = n_samples < n_ref ? n_samples : n_ref;
    float cos = cosine(audio, ref, n_cmp);
    float maxd = 0;
    for (long i=0;i<n_cmp;i++){ float e=fabsf(audio[i]-ref[i]); if (e>maxd) maxd=e; }
    printf("  Vocoder cosine=%.6f maxdiff=%.6e (C %d vs ref %ld)\n", cos, maxd, n_samples, n_ref);
    printf("  C  first12: "); for (int i=0;i<12 && i<n_samples;i++) printf("%.4f ", audio[i]);
    printf("\n  PY first12: "); for (long i=0;i<12 && i<n_ref;i++) printf("%.4f ", ref[i]);
    printf("\n");

    /* dump full C audio for windowed analysis */
    { FILE *df = fopen("build/vocoderref/audio_c.bin", "wb"); if (df) { fwrite(audio, sizeof(float), n_samples, df); fclose(df); } }

    wubumm_vocoder_destroy(v);
    free(latent); free(audio); free(ref);
    int pass = (cos > 0.999f) && (maxd < 1e-2f);
    printf("  %s\n", pass ? "PASS (parity)" : "FAIL");
    return pass ? 0 : 1;
}
