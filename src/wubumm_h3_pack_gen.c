/*
 * wubumm_h3_pack_gen.c — general H3 packed layout (refs + keyframes + cond audio).
 *
 * Transcribed from ComfyUI comfy/ldm/minimax/model.py `PackedLayout.__init__` (line 383) and its
 * helpers `_frame_grid`/`_video_t_spans`/`_video_t_grid`/`_audio_grid`/`_ref_t_span`.
 * Row order and time-cursor semantics are kept separate on purpose: the reference places keyframe
 * rows *before* the reference blocks while their anchor time is computed from a cursor that already
 * includes every reference span.
 */
#include "wubumm_h3_pack_gen.h"
#include "../src/wubumm_h3_pack.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define GEN_RESCALE (5.0 / 3.0)
#define GEN_SPATIAL_SCALE 32.0
static const int k_tok_frames[5] = {1, 4, 4, 4, 4};

/* _frame_grid(h, w): area-normalised axis per dim, 2x2 patches, *32. Returns rows, fills grid. */
static int gen_frame_grid(int h, int w, int patch, double *grid /* rows*2 */)
{
    int nh = h / patch, nw = w / patch;
    if (nh <= 0 || nw <= 0) return -1;
    double area = sqrt((double)h * (double)w);
    double *hg = (double *)malloc((size_t)nh * sizeof(double));
    double *wg = (double *)malloc((size_t)nw * sizeof(double));
    if (!hg || !wg) {
        free(hg);
        free(wg);
        return -1;
    }
    wubumm_h3_pack_spatial_grid(h, patch, area, hg);
    wubumm_h3_pack_spatial_grid(w, patch, area, wg);
    for (int i = 0; i < nh; i++)
        for (int j = 0; j < nw; j++) {
            grid[(i * nw + j) * 2 + 0] = hg[i];
            grid[(i * nw + j) * 2 + 1] = wg[j];
        }
    free(hg);
    free(wg);
    return nh * nw;
}

static double gen_sum_spans(int n)
{
    double acc = 0.0;
    for (int k = 0; k < n; k++) acc += GEN_RESCALE * (double)k_tok_frames[k % 5];
    return acc;
}

static double gen_ref_t_span(const wubumm_h3_ref *r)
{
    switch (r->kind) {
    case H3_REF_IMAGE: return 1.0;
    case H3_REF_AUDIO: return (double)r->ref_audio_t;
    case H3_REF_VIDEO:
    case H3_REF_VIDEO_AUDIO: {
        double a = (double)r->ref_audio_t;
        double v = gen_sum_spans(r->latent_t);
        return a > v ? a : v;
    }
    default: return 0.0;
    }
}

/* _audio_grid(cursor, t, w_low, w_high): channel-major stereo, t advancing per latent frame. */
static void gen_audio_grid(double *pos, int row0, double cursor, int t, double w_low, double w_high,
                           int tag, int *tags_out)
{
    for (int c = 0; c < 2; c++) {
        for (int j = 0; j < t; j++) {
            int row = row0 + c * t + j;
            pos[row * 3 + 0] = cursor + (double)j;
            pos[row * 3 + 1] = 0.0;
            pos[row * 3 + 2] = (c == 0) ? w_low : w_high;
            if (tags_out) tags_out[row] = tag;
        }
    }
}

/* _video_grid(vt, frame, cursor): non-uniform temporal grid x frame grid.
 *
 * Reference (comfy/ldm/minimax/model.py `_video_t_grid`):
 *     float(origin) + cat([0], spans[:-1].cumsum(0))
 * i.e. the spans are cumsummed FIRST, then the origin is added to every element once.
 * Folding the origin into the running sum (`t = cursor; t += span`) is mathematically the
 * same but a different association order: it drifts by up to a few ulp from the reference and
 * from wubumm_h3_pack_build (which does origin + acc), so the two packers disagreed on
 * 64-1024 rows. Accumulate the spans, then add the cursor. */
static void gen_video_grid(double *pos, int row0, int vt, const double *frame, int rows_per_frame,
                           double cursor, int tag, int *tags_out)
{
    double acc = 0.0;
    for (int f = 0; f < vt; f++) {
        const double t = cursor + acc; /* exclusive cumsum of the span of every earlier frame */
        for (int r = 0; r < rows_per_frame; r++) {
            int row = row0 + f * rows_per_frame + r;
            pos[row * 3 + 0] = t;
            pos[row * 3 + 1] = frame[r * 2 + 0];
            pos[row * 3 + 2] = frame[r * 2 + 1];
            if (tags_out) tags_out[row] = tag;
        }
        acc += GEN_RESCALE * (double)k_tok_frames[f % 5];
    }
}

void wubumm_h3_gen_free(wubumm_h3_gen_outputs *out)
{
    if (!out) return;
    free(out->position_ids);
    free(out->token_tags);
    free(out->img_pos);
    free(out->img_update);
    free(out->audio_pos);
    free(out->audio_update);
    free(out->segments);
    memset(out, 0, sizeof(*out));
}

int wubumm_h3_gen_build(const wubumm_h3_gen_inputs *in, wubumm_h3_gen_outputs *out)
{
    if (!in || !out) return -1;
    memset(out, 0, sizeof(*out));
    const int n_text = in->num_text, audio_t = in->audio_t;
    if (n_text < 0 || audio_t < 0 || in->latent_t <= 0 || in->latent_h <= 0 || in->latent_w <= 0)
        return -1;
    if (in->patch_h <= 0 || in->patch_w <= 0) return -1;
    if (in->num_keyframes > 0 && !in->keyframes) return -1;
    if (in->num_refs > 0 && !in->refs) return -1;

    const int target_rpf = (in->latent_h / in->patch_h) * (in->latent_w / in->patch_w);
    if (target_rpf <= 0) return -1;

    double *target_frame = (double *)malloc((size_t)target_rpf * 2 * sizeof(double));
    if (!target_frame) return -1;
    if (gen_frame_grid(in->latent_h, in->latent_w, in->patch_h, target_frame) != target_rpf) {
        free(target_frame);
        return -1;
    }
    const double w_low = target_frame[1];
    const double w_high = target_frame[(target_rpf - 1) * 2 + 1];

    /* pass 1: sizes */
    long n_cond = 0;
    for (int i = 0; i < in->num_keyframes; i++) {
        if (in->keyframes[i].latent_t > 0) n_cond += (long)in->keyframes[i].latent_t * target_rpf;
        if (in->keyframes[i].audio_lat > 0) n_cond += (long)in->keyframes[i].audio_lat * 2;
    }
    long n_refs = 0;
    for (int i = 0; i < in->num_refs; i++) {
        const wubumm_h3_ref *r = &in->refs[i];
        if (r->kind == H3_REF_IMAGE) {
            int rows = (r->latent_h / 2) * (r->latent_w / 2);
            if (rows <= 0) { free(target_frame); return -1; }
            n_refs += rows;
        } else if (r->kind == H3_REF_AUDIO) {
            n_refs += (long)r->ref_audio_t * 2;
        } else if (r->kind == H3_REF_VIDEO || r->kind == H3_REF_VIDEO_AUDIO) {
            int rows = (r->latent_h / 2) * (r->latent_w / 2);
            if (rows <= 0 || r->latent_t <= 0) { free(target_frame); return -1; }
            n_refs += (long)r->latent_t * rows + (long)r->ref_audio_t * 2;
        } else {
            free(target_frame);
            return -1;
        }
    }
    const long n_target_audio = (long)audio_t * 2;
    const long n_target_video = (long)in->latent_t * target_rpf;
    const long seq = (long)n_text + n_cond + n_refs + n_target_audio + n_target_video;
    if (seq <= 0 || seq > 1L << 24) {
        free(target_frame);
        return -1;
    }

    const int max_segments = 1 + 2 * in->num_keyframes + 2 * in->num_refs + 2;

    out->position_ids = (double *)calloc((size_t)seq * 3, sizeof(double));
    out->token_tags = (int *)calloc((size_t)seq, sizeof(int));
    out->img_pos = (int *)malloc((size_t)seq * sizeof(int));
    out->img_update = (int *)malloc((size_t)seq * sizeof(int));
    out->audio_pos = (int *)malloc((size_t)seq * sizeof(int));
    out->audio_update = (int *)malloc((size_t)seq * sizeof(int));
    out->segments = (wubumm_h3_segment *)calloc((size_t)max_segments, sizeof(wubumm_h3_segment));
    if (!out->position_ids || !out->token_tags || !out->img_pos || !out->img_update ||
        !out->audio_pos || !out->audio_update || !out->segments) {
        free(target_frame);
        wubumm_h3_gen_free(out);
        return -1;
    }
    out->seq_len = (int)seq;

    double *pos = out->position_ids;
    int *tags = out->token_tags;
    int seg = 0, row = 0;

    /* 1. text */
    for (int i = 0; i < n_text; i++) {
        pos[i * 3 + 0] = (double)i;
        tags[i] = in->text_token_tags ? (int)in->text_token_tags[i] : 1;
    }
    out->segments[seg++] = (wubumm_h3_segment){0, 0, n_text};
    row = n_text;

    /* keyframe anchors count from the target timeline, which sits after every reference span */
    double kf_cursor = (double)n_text;
    for (int i = 0; i < in->num_refs; i++) kf_cursor += gen_ref_t_span(&in->refs[i]);

    /* 2. keyframe condition rows */
    for (int i = 0; i < in->num_keyframes; i++) {
        const wubumm_h3_keyframe *kf = &in->keyframes[i];
        const double cond_t = kf_cursor + GEN_RESCALE * kf->frame_index;
        if (kf->latent_t > 0) {
            int n = kf->latent_t * target_rpf;
            gen_video_grid(pos, row, kf->latent_t, target_frame, target_rpf, cond_t,
                           in->video_tag, tags);
            for (int k = 0; k < n; k++) {
                out->img_pos[out->n_img] = row + k;
                out->img_update[out->n_img] = 0;
                out->n_img++;
            }
            out->segments[seg++] = (wubumm_h3_segment){1, row, row + n};
            row += n;
        }
        if (kf->audio_lat > 0) {
            int n = kf->audio_lat * 2;
            gen_audio_grid(pos, row, cond_t, kf->audio_lat, w_low, w_high, in->audio_tag, tags);
            for (int k = 0; k < n; k++) {
                out->audio_pos[out->n_audio_rows] = row + k;
                out->audio_update[out->n_audio_rows] = 0;
                out->n_audio_rows++;
            }
            out->segments[seg++] = (wubumm_h3_segment){2, row, row + n};
            row += n;
        }
    }

    /* 3. reference blocks */
    double cursor = (double)n_text;
    for (int i = 0; i < in->num_refs; i++) {
        const wubumm_h3_ref *r = &in->refs[i];
        if (r->kind == H3_REF_IMAGE) {
            int rpf = (r->latent_h / 2) * (r->latent_w / 2);
            double *grid = (double *)malloc((size_t)rpf * 2 * sizeof(double));
            if (!grid || gen_frame_grid(r->latent_h, r->latent_w, 2, grid) != rpf) {
                free(grid);
                free(target_frame);
                wubumm_h3_gen_free(out);
                return -1;
            }
            for (int k = 0; k < rpf; k++) {
                pos[(row + k) * 3 + 0] = cursor;
                pos[(row + k) * 3 + 1] = grid[k * 2 + 0];
                pos[(row + k) * 3 + 2] = grid[k * 2 + 1];
                tags[row + k] = in->video_tag;
                out->img_pos[out->n_img] = row + k;
                out->img_update[out->n_img] = 0;
                out->n_img++;
            }
            free(grid);
            out->segments[seg++] = (wubumm_h3_segment){3, row, row + rpf};
            row += rpf;
            cursor += 1.0;
        } else if (r->kind == H3_REF_AUDIO) {
            int t = r->ref_audio_t;
            gen_audio_grid(pos, row, cursor, t, w_low, w_high, in->audio_tag, tags);
            for (int k = 0; k < t * 2; k++) {
                out->audio_pos[out->n_audio_rows] = row + k;
                out->audio_update[out->n_audio_rows] = 0;
                out->n_audio_rows++;
            }
            if (t > 0) out->segments[seg++] = (wubumm_h3_segment){4, row, row + t * 2};
            row += t * 2;
            cursor += (double)t;
        } else { /* video / video_audio */
            int rpf = (r->latent_h / 2) * (r->latent_w / 2);
            double *grid = (double *)malloc((size_t)rpf * 2 * sizeof(double));
            if (!grid || gen_frame_grid(r->latent_h, r->latent_w, 2, grid) != rpf) {
                free(grid);
                free(target_frame);
                wubumm_h3_gen_free(out);
                return -1;
            }
            const double rw_low = grid[1];
            const double rw_high = grid[(rpf - 1) * 2 + 1];
            if (r->ref_audio_t > 0) {
                int t = r->ref_audio_t;
                gen_audio_grid(pos, row, cursor, t, rw_low, rw_high, in->audio_tag, tags);
                for (int k = 0; k < t * 2; k++) {
                    out->audio_pos[out->n_audio_rows] = row + k;
                    out->audio_update[out->n_audio_rows] = 0;
                    out->n_audio_rows++;
                }
                out->segments[seg++] = (wubumm_h3_segment){4, row, row + t * 2};
                row += t * 2;
            }
            int n = r->latent_t * rpf;
            gen_video_grid(pos, row, r->latent_t, grid, rpf, cursor, in->video_tag, tags);
            for (int k = 0; k < n; k++) {
                out->img_pos[out->n_img] = row + k;
                out->img_update[out->n_img] = 0;
                out->n_img++;
            }
            out->segments[seg++] = (wubumm_h3_segment){3, row, row + n};
            row += n;
            double span_v = gen_sum_spans(r->latent_t);
            double span_a = (double)r->ref_audio_t;
            cursor += span_a > span_v ? span_a : span_v;
        }
    }

    /* 4. target audio, 5. target video — both start at the same cursor */
    if (audio_t > 0) {
        gen_audio_grid(pos, row, cursor, audio_t, w_low, w_high, in->audio_tag, tags);
        for (int k = 0; k < audio_t * 2; k++) {
            out->audio_pos[out->n_audio_rows] = row + k;
            out->audio_update[out->n_audio_rows] = 1;
            out->n_audio_rows++;
        }
        out->segments[seg++] = (wubumm_h3_segment){5, row, row + audio_t * 2};
        row += audio_t * 2;
    }
    gen_video_grid(pos, row, in->latent_t, target_frame, target_rpf, cursor, in->video_tag, tags);
    for (int k = 0; k < in->latent_t * target_rpf; k++) {
        out->img_pos[out->n_img] = row + k;
        out->img_update[out->n_img] = 1;
        out->n_img++;
    }
    out->segments[seg++] = (wubumm_h3_segment){6, row, row + in->latent_t * target_rpf};
    row += in->latent_t * target_rpf;
    out->n_segments = seg;

    free(target_frame);
    if (row != out->seq_len) {
        wubumm_h3_gen_free(out);
        return -1;
    }
    return 0;
}
