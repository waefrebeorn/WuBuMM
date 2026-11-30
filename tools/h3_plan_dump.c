/* h3_plan_dump.c -- print h3v_temporal_plan() for a latent length so the assembler can be driven by the
 * SAME plan the decoder uses, instead of guessing a trim. Prints one CSV row per segment:
 *     chunk,split,raw_f0,raw_f1,is_overlap,blend_frames,len
 * plus a total, which for T=37 must come to the clip's frame count (124 on the 17n+5 lattice).
 * Build: gcc -std=c11 -O2 -Isrc -o build/h3_plan_dump.exe tools/h3_plan_dump.c src/wubumm_vae_temporal.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include "wubumm_vae_temporal.h"

int main(int argc, char **argv) {
    int T = argc > 1 ? atoi(argv[1]) : 37;
    h3v_seg_t segs[H3V_MAX_SEG];
    int n = h3v_temporal_plan(T, segs, H3V_MAX_SEG);
    if (n < 0) { fprintf(stderr, "plan failed for T=%d\n", T); return 1; }
    long total = 0;
    printf("chunk,split,raw_f0,raw_f1,is_overlap,blend_frames,len\n");
    for (int i = 0; i < n; i++) {
        int len = segs[i].raw_f1 - segs[i].raw_f0;
        printf("%d,%d,%d,%d,%d,%d,%d\n", segs[i].chunk, segs[i].split, segs[i].raw_f0, segs[i].raw_f1,
               segs[i].is_overlap, segs[i].blend_frames, len);
        if (!segs[i].is_overlap) total += len;
    }
    printf("#TOTAL_OUTPUT,%ld\n", total);
    printf("#EXPECTED,%d\n", h3v_temporal_frame_count(T));
    return 0;
}
