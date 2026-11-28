/*
 * wubumm_vae_temporal.h — H3 VAE temporal chunk plan (opaque, self-contained).
 *
 * The plan is derived from the reference implementation in
 * ComfyUI/comfy/ldm/minimax/vae.py. See wubumm_vae_temporal.c for the ported
 * algorithm and the exact parameter values.
 *
 * Semantics of one segment: take raw frames [raw_f0, raw_f1) OF CHUNK chunk's own
 * decode (each latent token decodes to vae_ratio_t = 4 raw frames, so a chunk of
 * `clip_token_len` tokens produces `clip_token_len * 4` raw frames). Segments with
 * split == 0 are written in order; a segment with split > 0 is HELD as the overlap
 * input for the next chunk. When a split-0 segment has blend_frames > 0, its first
 * blend_frames frames are blended with the held overlap using the reference's linear
 * ramp (weight_a = 1 - p/e, weight_b = p/e).
 */
#ifndef WUBUMM_VAE_TEMPORAL_H
#define WUBUMM_VAE_TEMPORAL_H

#ifdef __cplusplus
extern "C" {
#endif

/* vae_ratio_t: raw output frames per latent token. */
#define H3V_RATIO_T            4
/* (-clip_length) % vae_ratio_t = 3: frames dropped from the head of EVERY split. */
#define H3V_FRAME_PRE_PADDING  3
/* max(token_overlap * vae_ratio_t - frame_pre_padding, 0) = 5. */
#define H3V_FRAME_OVERLAP      5
/* Upper bound on segments we can describe without allocation (T up to ~200). */
#define H3V_MAX_SEG          256

typedef struct {
    int chunk;         /* which temporal chunk this segment comes from            */
    int split;         /* 0 = written in order, >0 = held as the next overlap    */
    int raw_f0;        /* inclusive start, in this chunk's raw frame space        */
    int raw_f1;        /* exclusive end                                          */
    int is_overlap;    /* 1 when this segment is held for blending rather than written */
    int blend_frames;  /* frames at the head to blend with a previously held overlap */
} h3v_seg_t;

/* Reference _decode_temporal_chunks(): returns 0 on success, -1 for t_latent <= 0. */
int h3v_temporal_chunks(int t_latent, int *pad_tokens, int *num_chunks);

/* Build the full segment plan. Returns the number of segments (which may exceed max_seg,
 * in which case only the first max_seg are written), or -1 on bad input. For T = 7 this
 * returns 2 segments: [3,20) then [23,28) => 22 output frames. */
int h3v_temporal_plan(int t_latent, h3v_seg_t *segs, int max_seg);

/* Reference _decode_temporal_pad_frames(): duplicate frames from padded tail tokens. */
int h3v_temporal_pad_frames(int t_latent, int pad_tokens);

/* Total output frames for t_latent, or -1 if the plan does not fit H3V_MAX_SEG.
 * T = 7 -> 22 (the reference's 17n+5 lattice), against a naive T*4 = 28. */
int h3v_temporal_frame_count(int t_latent);

#ifdef __cplusplus
}
#endif
#endif /* WUBUMM_VAE_TEMPORAL_H */
