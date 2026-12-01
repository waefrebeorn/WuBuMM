/*
 * wubumm_h3_pack_gen.h — general H3 packed layout: reference blocks + keyframes + cond audio.
 *
 * Covers ComfyUI's `PackedLayout` (comfy/ldm/minimax/model.py, class at line 383):
 *
 *   [text | keyframe cond rows | reference blocks | target audio | target video]
 *
 * Everything is float64 (t,h,w) like the reference. Where the reference reserves the reference
 * spans before placing keyframe rows (cursor = text_len + sum(ref spans)) that ordering is kept
 * explicitly, because the packed row order and the time cursor are different things.
 *
 * C11, no dependencies beyond libc/libm.
 */
#ifndef WUBUMM_H3_PACK_GEN_H
#define WUBUMM_H3_PACK_GEN_H

#include <stddef.h>

#define H3_REF_IMAGE       0
#define H3_REF_AUDIO       1
#define H3_REF_VIDEO       2
#define H3_REF_VIDEO_AUDIO 3

typedef struct {
    int kind;      /* H3_REF_* */
    int latent_t;  /* video refs only */
    int latent_h;  /* image/video refs */
    int latent_w;
    int ref_audio_t; /* audio / video_audio refs */
} wubumm_h3_ref;

typedef struct {
    double frame_index; /* resolved pixel frame the keyframe sits on */
    int latent_t;       /* >0: emit cond video rows */
    int audio_lat;      /* >0: emit cond audio rows */
} wubumm_h3_keyframe;

typedef struct {
    int kind; /* "text", "cond", "cond_audio", "ref_img", "ref_audio", "audio", "video" */
    int start, stop;
} wubumm_h3_segment;

typedef struct {
    int num_text;
    const unsigned char *text_token_tags;

    int latent_t, latent_h, latent_w;
    int patch_t, patch_h, patch_w;

    int audio_t; /* latent frames; stereo -> audio_t*2 rows */

    int num_keyframes;
    const wubumm_h3_keyframe *keyframes;

    int num_refs;
    const wubumm_h3_ref *refs;

    int audio_tag, video_tag;
} wubumm_h3_gen_inputs;

typedef struct {
    int seq_len;
    double *position_ids; /* seq*3 */
    int *token_tags;
    int *img_pos, *img_update;     /* rows the image/video stream writes */
    int *audio_pos, *audio_update; /* rows the audio stream writes */
    int n_img, n_audio_rows;
    wubumm_h3_segment *segments;
    int n_segments;
} wubumm_h3_gen_outputs;

int wubumm_h3_gen_build(const wubumm_h3_gen_inputs *in, wubumm_h3_gen_outputs *out);
void wubumm_h3_gen_free(wubumm_h3_gen_outputs *out);

#endif /* WUBUMM_H3_PACK_GEN_H */
