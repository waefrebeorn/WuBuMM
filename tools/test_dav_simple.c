#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_dav.h"

int main() {
    wubumm_dav_t *dav = wubumm_dav_create("build/dav_weights", 24000);
    if (!dav) { fprintf(stderr, "FAIL\n"); return 1; }

    float audio[24000];
    for (int i = 0; i < 24000; i++)
        audio[i] = sinf(2.0f * 3.14159265f * 440.0f * i / 24000.0f);

    float latent[64 * 100];
    fprintf(stderr, "Calling encode...\n");
    int frames = wubumm_dav_encode(dav, audio, latent, 24000);
    fprintf(stderr, "Frames: %d\n", frames);

    if (frames > 0) {
        fprintf(stderr, "First 8 latent: ");
        for (int i = 0; i < 8; i++) fprintf(stderr, "%.4f ", latent[i]);
        fprintf(stderr, "\n");
    }

    wubumm_dav_destroy(dav);
    return 0;
}
