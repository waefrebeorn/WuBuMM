/* wubumm_codecopsd.h — CodecOPSD condition-token pruning (C11, no libav).
 *
 * Method (Kiteretsu77/CodecOPSD, arXiv 2611.31184; H3 Ref2VA variant):
 *   sequence-wise H3 appends every reference frame to the token sequence, so the condition cost grows
 *   with reference count. CodecOPSD keeps only the reference tokens a video codec cannot predict:
 *   a token is KEPT when the codec needed motion or reproduced luma residuals there, and DROPPED when
 *   it was cheap to predict (skip macroblocks). A rank-128 LoRA, trained on-policy on the kept tokens,
 *   recovers quality, measured at ~-70% condition tokens and 1.87x faster denoising.
 *
 * This module is the pruning half only: signals in, keep-mask out. It takes the per-macroblock motion
 * and residual planes from any producer (an H.264 pass today, our own block matcher next), so it has
 * no codec dependency and is testable on a laptop.
 *
 * Geometry: one H3 video token is 32x32 pixels, i.e. a 2x2 group of 16x16 macroblocks.
 *
 * Reference implementation compared against: D:/engines/tela/native/src/engine/codecopsd.cpp
 */
#ifndef WUBUMM_CODECOPSD_H
#define WUBUMM_CODECOPSD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CODECOPSD_TOKEN_PX 32
#define CODECOPSD_MB_PX    16
#define CODECOPSD_GROUP_STEP 4   /* frame sub-sampling inside a 17-frame clip */
#define CODECOPSD_CLIP       17

typedef struct {
    float motion_px;            /* keep threshold on motion magnitude, in output pixels */
    float residual;             /* keep threshold on mean luma residual */
    float residual_short_side;  /* >0: scale the residual threshold by short side, 0 disables */
    float scale;                /* global signal scale (1.0 = reference behaviour) */
} codecopsd_thresh;

/* one frame group's macroblock planes */
typedef struct {
    const int32_t *motion;      /* [mb_h][mb_w] squared motion magnitude, or |mv| in px^2 */
    const int32_t *res;         /* [mb_h][mb_w] summed luma residual per macroblock */
    const uint8_t *skip;        /* [mb_h][mb_w] 1 = codec skipped (predicted) this macroblock */
} codecopsd_planes;

/* Frame-group starts for a clip of `num_frames`: a new group every 17 frames, then every 4th frame
 * inside the group. Reference: codecopsd.cpp frame_groups(). Returns the count; `out` must hold
 * ceil(num_frames / 1) worst case (num_frames entries). */
int codecopsd_frame_groups(int num_frames, int *out, int out_cap);

/* Pool macroblock planes to token resolution.
 *   motion_tok[g][h_tok][w_tok] = sqrt(max over the group's frames and the token's 4 MBs of motion)
 *   res_tok   [g][h_tok][w_tok] = max over frames of (sum of the 4 MB residuals) / (32*32)
 * Non-skipped macroblocks participate; a skipped one contributes nothing (motion 0, residual 0).
 * Returns 0, or -1 on bad arguments. `starts` must be the array written by codecopsd_frame_groups. */
int codecopsd_pool(const codecopsd_planes *planes_per_frame, int n_frames,
                   const int *starts, int t_tok, int h_tok, int w_tok,
                   float *motion_tok, float *res_tok);

/* keep[i] = (motion[i] >= tau_m || res[i] > tau_r).
 * tau_m = motion_px * scale * sqrt(h*w / (480*640))
 * tau_r = residual * scale, scaled by sqrt(short / max(short, min(h,w))) when short > 0.
 * Returns 0, or -1 on bad arguments. */
int codecopsd_threshold_mask(const float *motion_tok, const float *res_tok, size_t n,
                             const codecopsd_thresh *t, int h, int w, uint8_t *keep);

/* Fractional rank in [0,1] of each value, ties sharing their mean rank (the reference's "pcrg" mode). */
int codecopsd_percentile_rank(const float *values, size_t n, float *out);

/* In-place min-max normalisation; a constant input becomes all zeros. */
void codecopsd_minmax_normalize(float *v, size_t n);

/* Kept-token count for a mask. */
size_t codecopsd_kept_count(const uint8_t *keep, size_t n);

/* Drop rate as a fraction in [0,1]. */
double codecopsd_drop_rate(const uint8_t *keep, size_t n);

#ifdef __cplusplus
}
#endif
#endif /* WUBUMM_CODECOPSD_H */
