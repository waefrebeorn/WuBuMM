/*
 * wubumm_vae_tiles.c — see header. Ported from ComfyUI vae.py split_tiles()
 * (lines 424-446) with the arithmetic kept in the same order.
 */
#include "wubumm_vae_tiles.h"

#include <stdlib.h>

int h3v_split_tiles(int input_len, int tile_size, int overlap_min, int vae_ratio,
                    h3v_tile_span_t *out, int max_tiles) {
    if (input_len <= 0 || tile_size <= 0 || vae_ratio <= 0 || max_tiles <= 0) return -1;
    if (input_len <= tile_size) {
        out[0].start = 0;
        out[0].len = input_len;
        out[0].overlap = 0;
        return 1;
    }
    int n = (input_len + tile_size - 1) / tile_size;
    int remaining = 0;
    for (;;) {
        int sum = overlap_min * (n - 1);
        remaining = tile_size * n - sum - input_len;
        if (remaining >= 0) break;
        n++;
    }
    if (n > max_tiles) return -1;
    /* overlaps[i] = overlap between tile i and tile i+1, slack spread round-robin. */
    int *overlaps = (int *)malloc((size_t)(n - 1) * sizeof(int));
    if (!overlaps) return -1;
    for (int i = 0; i < n - 1; i++) overlaps[i] = overlap_min;
    int remaining_units = remaining / vae_ratio;
    for (int i = 0; i < remaining_units; i++) overlaps[i % (n - 1)] += vae_ratio;
    int start = 0;
    for (int i = 0; i < n; i++) {
        out[i].start = start;
        out[i].len = tile_size;
        out[i].overlap = (i < n - 1) ? overlaps[i] : 0;
        if (i < n - 1) start += tile_size - overlaps[i];
    }
    free(overlaps);
    return n;
}
