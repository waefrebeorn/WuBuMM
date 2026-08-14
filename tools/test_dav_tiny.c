#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_dav.h"
int main() {
    wubumm_dav_t *dav = wubumm_dav_create("build/dav_weights", 100);
    if (!dav) return 1;
    float audio[100]; for (int i=0;i<100;i++) audio[i]=0.0f;
    float latent[64*10];
    int frames = wubumm_dav_encode(dav, audio, latent, 100);
    fprintf(stderr, "frames=%d\n", frames);
    wubumm_dav_destroy(dav);
    return 0;
}
