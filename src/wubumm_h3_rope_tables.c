/* wubumm_h3_rope_tables.c — build the engine's 96-wide rotary tables from a take directory.
 *
 * Contract: a take directory may contain
 *   positions.txt      one "<t> <h> <w>" per packed row, float64 (see wubumm_h3_rope_load_positions)
 *   rope_inv_freq.f32  the checkpoint's own rope.inv_freq buffer (16 fp32)
 *
 * When both are present and consistent with the engine's token count the tables are built from the
 * packed layout: three axes, text-length offset, 5/3 pixel-frame clock. Otherwise the engine keeps
 * its legacy token-index tables — unless `require` is set, in which case this returns -1 so the
 * caller can refuse to run rather than silently emit a non-reference basis.
 *
 * Kept out of wubumm_h3.c so it can be tested without the q8 block library.
 */
#include "wubumm_h3_rope.h"

#include <stdio.h>
#include <stdlib.h>

int wubumm_h3_rope_tables_from_dir(const char *dir, int tokens, float *cos_out, float *sin_out,
                                  int require)
{
    if (!dir || tokens <= 0 || !cos_out || !sin_out) return -1;

    char pos_path[2048];
    char inv_path[2048];
    snprintf(pos_path, sizeof(pos_path), "%s/positions.txt", dir);

    double *pos = NULL;
    int npos = 0;
    if (wubumm_h3_rope_load_positions(pos_path, &pos, &npos) != 0) {
        if (require) fprintf(stderr, "h3: H3_ROPE_PACKED=1 but %s is missing\n", pos_path);
        return require ? -1 : 0;
    }

    float inv[64];
    snprintf(inv_path, sizeof(inv_path), "%s/rope_inv_freq.f32", dir);
    int nfreq = wubumm_h3_rope_load_inv_freq(inv_path, inv, 64);
    if (nfreq <= 0) {
        nfreq = 16;
        wubumm_h3_rope_default_inv_freq(inv, nfreq);
        fprintf(stderr, "h3: %s not found - using 10000^(-i/%d), %d freqs\n", inv_path, nfreq, nfreq);
    }

    int ok = 0;
    if (npos != tokens) {
        fprintf(stderr, "h3: %s has %d rows, engine token count is %d\n", pos_path, npos, tokens);
        /* The rows must match the take's text+audio+latent packing exactly. Name the remedy: an
         * earlier session lost runs to this mismatch looking like a silent exit. */
        fprintf(stderr, "h3: regenerate with: gen_h3_positions <weights_dir> <text_len> <audio_t> "
                        "<latent_t> <latent_h> <latent_w>\n");
    } else if (nfreq * 6 != 96) {
        fprintf(stderr, "h3: %d freqs cannot fill the 96-wide rotary table (need 16)\n", nfreq);
    } else {
        const int width = 3 * nfreq;
        float *hc = (float *)malloc((size_t)tokens * (size_t)width * sizeof(float));
        float *hs = (float *)malloc((size_t)tokens * (size_t)width * sizeof(float));
        if (hc && hs && wubumm_h3_rope_freqs(pos, tokens, inv, nfreq, hc, hs) == 0 &&
            wubumm_h3_rope_duplicate(hc, tokens, width, cos_out) == 0 &&
            wubumm_h3_rope_duplicate(hs, tokens, width, sin_out) == 0) {
            ok = 1;
        }
        free(hc);
        free(hs);
    }
    free(pos);

    if (!ok) {
        if (require) fprintf(stderr, "h3: refusing to fall back to the legacy token-index rotary basis\n");
        return require ? -1 : 0;
    }
    return 1;
}
