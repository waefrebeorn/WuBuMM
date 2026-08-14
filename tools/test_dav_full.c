#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_dav.h"
int main() {
    int N = 48000;
    wubumm_dav_t *dav = wubumm_dav_create("build/dav_weights", N);
    if (!dav) return 1;
    float *audio = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) audio[i] = sinf(2.0f * 3.14159265f * 440.0f * i / 24000.0f);
    float latent[64*10];
    int frames = wubumm_dav_encode(dav, audio, latent, N);
    if (frames > 0) {
        printf("Frames: %d\n", frames);
        printf("First 8: ");
        for (int i = 0; i < 8; i++) printf("%.4f ", latent[i]);
        printf("\n");
        double mn=1e10,mx=-1e10,sum=0;
        for (int i=0;i<64*frames;i++){if(latent[i]<mn)mn=latent[i];if(latent[i]>mx)mx=latent[i];sum+=latent[i];}
        printf("Range: [%.4f, %.4f] Mean: %.4f\n", mn, mx, sum/(64*frames));
    }
    free(audio);
    wubumm_dav_destroy(dav);
    return 0;
}
