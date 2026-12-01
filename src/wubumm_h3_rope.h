/* wubumm_h3_rope.h — H3 rotary tables from the packed layout's float64 positions.
 *
 * Reference: comfy/ldm/minimax/model.py::MiniMaxH3Model.rope_freqs
 *
 *     pos = position_ids.to(torch.float32)            # float64 -> fp32 FIRST
 *     per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)   # [S, 3, 16]
 *     half = cat((t_f, h_f, w_f), dim=-1)            # [S, 48]
 *     return cat((half, half), dim=-1)               # [S, 96]
 *
 * Two things the old engine path got wrong and this module fixes:
 *   1. the rotation used the token INDEX (one axis) instead of the packed layout's (t, h, w)
 *      coordinates, so spatial rows and the non-uniform temporal grid were all rotated as if
 *      the sequence were 1-D;
 *   2. positions were integers, throwing away the fractional clock (5/3 per pixel frame, plus
 *      the text-length offset).
 *
 * Cast order matters: the position is narrowed to fp32 first, then multiplied by the fp32
 * inv_freq — that is the reference's rounding, and doing the angle in float64 instead changes the
 * table for large positions.
 *
 * Bit-equality with the golden fixture is NOT a reachable target and must not be chased: on this
 * fixture glibc's cosf and correctly-rounded double-cos produce identical fp32 values (measured),
 * yet 22/384 of those still differ from the fixture by 1 ulp, because the fixture was produced by a
 * different libm. The parity claim is therefore "<= 1 fp32 ulp", asserted in
 * tools/check_h3_rope_fixture.py.
 */
#ifndef WUBUMM_H3_ROPE_H
#define WUBUMM_H3_ROPE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Angles for one token: angle[axis*n_freq + i] = (float)pos[axis] * inv_freq[i].
 * cos_out/sin_out hold seq * 3 * n_freq floats. Returns 0 on success, -1 on bad arguments. */
int wubumm_h3_rope_freqs(const double *positions, int seq, const float *inv_freq, int n_freq,
                         float *cos_out, float *sin_out);

/* The model consumes the half-width table twice: out[s][d] = out[s][width + d] = in[s][d].
 * width is 3 * n_freq (48 for n_freq = 16). Returns 0 on success. */
int wubumm_h3_rope_duplicate(const float *in, int seq, int width, float *out);

/* Read the packed layout's positions: one "<t> <h> <w>" per line, '#' starts a comment.
 * Allocates *out (seq*3 doubles, caller frees). Returns 0 on success, -1 on failure. */
int wubumm_h3_rope_load_positions(const char *path, double **out, int *seq);

/* Read a raw little-endian fp32 checkpoint buffer (rope.inv_freq): n = size / 4, capped at cap.
 * Returns the count, or -1 on failure. */
int wubumm_h3_rope_load_inv_freq(const char *path, float *out, int cap);

/* The model's own inv_freq law, used ONLY when the checkpoint buffer is unavailable: the reference
 * reads the buffer, it does not recompute it. */
void wubumm_h3_rope_default_inv_freq(float *out, int n_freq);

/* Build the engine's 96-wide (tokens*96) rotary tables from a take directory. Returns 1 when the
 * packed layout was used, 0 when it was unavailable and the caller should keep its legacy tables,
 * -1 when `require` is set and the packed layout is missing or inconsistent. */
int wubumm_h3_rope_tables_from_dir(const char *dir, int tokens, float *cos_out, float *sin_out,
                                  int require);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_H3_ROPE_H */
