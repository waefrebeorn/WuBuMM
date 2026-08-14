#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_dav.h"

int main() {
    fprintf(stderr, "Creating DAV with max_samples=48000...\n");
    wubumm_dav_t *dav = wubumm_dav_create("build/dav_weights", 48000);
    if (!dav) { fprintf(stderr, "FAIL: create returned NULL\n"); return 1; }
    fprintf(stderr, "DAV created OK\n");
    
    float audio[48000];
    for (int i = 0; i < 48000; i++) audio[i] = sinf(2.0f * 3.14159265f * 440.0f * i / 24000.0f);
    float latent[64*10];
    
    fprintf(stderr, "Calling encode...\n");
    fflush(stderr);
    int frames = wubumm_dav_encode(dav, audio, latent, 48000);
    fprintf(stderr, "Frames: %d\n", frames);
    
    wubumm_dav_destroy(dav);
    return 0;
}
