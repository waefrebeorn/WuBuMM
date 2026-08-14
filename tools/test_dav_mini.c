#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_dav.h"

int main() {
    fprintf(stderr, "Creating DAV...\n");
    wubumm_dav_t *dav = wubumm_dav_create("build/dav_weights", 48000);
    if (!dav) { fprintf(stderr, "FAIL\n"); return 1; }
    fprintf(stderr, "DAV created. Encoding 100 samples...\n");
    float audio[100], latent[64*10];
    for (int i = 0; i < 100; i++) audio[i] = 0.0f;
    int frames = wubumm_dav_encode(dav, audio, latent, 100);
    fprintf(stderr, "Frames: %d\n", frames);
    wubumm_dav_destroy(dav);
    return 0;
}
