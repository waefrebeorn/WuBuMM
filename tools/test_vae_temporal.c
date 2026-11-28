/* test_vae_temporal.c — gate the C11 temporal plan against the Python reference.
 *
 * Prints one CSV row per T so a Python script implementing ComfyUI's
 * _decode_temporal_chunks / _decode_temporal_frame_plan can be diffed against it.
 * No allocation, no GPU, no checkpoint: this is pure integer arithmetic, so it can be
 * run exhaustively.
 *
 * Build: cl /O2 /std=c11 /Fe:build\test_vae_temporal.exe tools\test_vae_temporal.c src\wubumm_vae_temporal.c /I src
 * Usage: build\test_vae_temporal.exe [max_T]
 */
#include <stdio.h>
#include <stdlib.h>
#include "wubumm_vae_temporal.h"

int main(int argc, char **argv) {
    int maxT = (argc > 1) ? atoi(argv[1]) : 40;
    if (maxT < 1) maxT = 40;
    printf("T,pad_tokens,num_chunks,segments,frames\n");
    for (int T = 1; T <= maxT; T++) {
        int pad = 0, nch = 0;
        if (h3v_temporal_chunks(T, &pad, &nch) != 0) { printf("%d,ERR,0,0,0\n", T); continue; }
        h3v_seg_t segs[H3V_MAX_SEG];
        int nseg = h3v_temporal_plan(T, segs, H3V_MAX_SEG);
        int frames = h3v_temporal_frame_count(T);
        printf("%d,%d,%d,%d,%d\n", T, pad, nch, nseg, frames);
    }
    return 0;
}
