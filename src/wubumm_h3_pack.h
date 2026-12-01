/*
 * wubumm_h3_pack.h — H3 packed-sequence layout builder.
 *
 * Builds the [text | keyframe conditions | target audio | target video] row layout, its float64
 * (t,h,w) rotary positions, its per-row modality tags and its index vectors.
 *
 * Reference: diffusers/modular_pipelines/minimax_h3/before_denoise.py
 *            MiniMaxH3BeforeDenoiseStep.build_packed_sequence (and its _spatial/_temporal helpers).
 * The float64 grids are reproduced operation-for-operation, not re-derived: np.linspace(endpoint=False)
 * is `start + arange(n) * ((stop-start)/n)`, and the "last" keyframe anchor sums with numpy's
 * pairwise summation while the ref2va soundtrack sums sequentially. Both live here.
 *
 * No dependencies beyond libc/libm. C11.
 */
#ifndef WUBUMM_H3_PACK_H
#define WUBUMM_H3_PACK_H

#include <stddef.h>

#define WUBUMM_H3_PACK_TAG_VIDEO 0
#define WUBUMM_H3_PACK_TAG_TEXT  1

typedef struct {
    /* text rows */
    int num_text_tokens;
    const unsigned char *text_token_tags; /* num_text_tokens entries: 0 = keyframe vision row, 1 = text */

    /* target geometry */
    int num_latent_frames;
    int latent_height;
    int latent_width;
    int patch_t, patch_h, patch_w;

    /* soundtrack */
    int num_audio_latents;
    int audio_channels;
    int audio_tag;
    int video_tag;

    /* keyframe conditioning blocks, in packed order; anchor is "first" or "last" */
    int num_keyframes;
    const char *const *keyframe_anchors;
} wubumm_h3_pack_inputs;

typedef struct {
    int seq_len;
    double *position_ids; /* seq_len * 3, row-major (t, h, w) */
    int *token_tags;      /* seq_len */
    int *video_indices;
    int n_video;
    int *audio_indices;
    int n_audio;
    int *text_indices;
    int n_text;
    int num_condition_rows;
    int num_condition_audio_rows;
} wubumm_h3_pack_outputs;

/* Returns 0 on success, -1 on invalid input or allocation failure. Outputs must be freed with
 * wubumm_h3_pack_free() (safe on a zero-initialised struct). */
int wubumm_h3_pack_build(const wubumm_h3_pack_inputs *in, wubumm_h3_pack_outputs *out);
void wubumm_h3_pack_free(wubumm_h3_pack_outputs *out);

/* Exposed for the parity harness only. */
double wubumm_h3_pack_pairwise_sum(const double *values, int n);
int wubumm_h3_pack_spatial_grid(int dim, int patch, double sqrt_area, double *out);
int wubumm_h3_pack_temporal_grid(int num_latent_frames, double origin, double *out);

#endif /* WUBUMM_H3_PACK_H */
