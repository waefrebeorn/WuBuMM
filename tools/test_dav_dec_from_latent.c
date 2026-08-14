/*
 * tools/test_dav_dec_from_latent.c - DAV decoder test with PyTorch latent.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "wubumm_dav.h"

int main() {
    /* Load latent from file */
    FILE *f = fopen("build/post_flow_latent.npy", "rb");
    if (!f) { fprintf(stderr, "FAIL: open latent\n"); return 1; }
    
    /* Skip NPY header (8 bytes magic + 2 bytes len + header + data) */
    /* Simple: read until we find the data after the header */
    char hdr[256];
    fread(hdr, 1, 8, f);  /* magic */
    unsigned short hdr_len;
    fread(&hdr_len, 2, 1, f);
    fread(hdr, 1, hdr_len, f);  /* header string */
    
    /* Now read float data: 64 * 2 = 128 floats */
    int n = 128;
    float *latent = (float *)malloc(n * sizeof(float));
    fread(latent, sizeof(float), n, f);
    fclose(f);
    
    printf("Loaded latent: %d values, range=[%.4f, %.4f]\n", n, latent[0], latent[1]);
    
    /* Create DAV decoder */
    wubumm_dav_t *dav = wubumm_dav_create("build/dav_weights", 48000);
    if (!dav) { fprintf(stderr, "FAIL: create\n"); return 1; }
    
    /* Decode */
    float *audio = (float *)malloc(48000 * sizeof(float));
    int samples = wubumm_dav_decode(dav, latent, audio, 2);
    printf("Decoded: %d samples\n", samples);
    
    if (samples > 0) {
        float mn = 1e30, mx = -1e30, sum = 0;
        int nan = 0;
        for (int i = 0; i < samples; i++) {
            if (!isfinite(audio[i])) nan++;
            else {
                if (audio[i] < mn) mn = audio[i];
                if (audio[i] > mx) mx = audio[i];
                sum += audio[i] * audio[i];
            }
        }
        printf("Output: range=[%.6f, %.6f], rms=%f, NaN=%d/%d\n", mn, mx, sqrtf(sum/samples), nan, samples);
        printf("First 8: ");
        for (int i = 0; i < 8 && i < samples; i++) printf("%.6f ", audio[i]);
        printf("\n");
    }
    
    free(audio); free(latent);
    wubumm_dav_destroy(dav);
    return 0;
}
