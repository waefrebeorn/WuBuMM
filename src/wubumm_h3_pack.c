/*
 * wubumm_h3_pack.c — H3 packed-sequence layout builder. See the header for the contract.
 *
 * Everything numeric here is a transcription of the reference's float64 arithmetic, not a
 * re-derivation. Where the reference differs between call sites (pairwise vs sequential
 * summation) both paths exist and are selected explicitly.
 */
#include "wubumm_h3_pack.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define PACK_ROPE_FRAME_RESCALE (5.0 / 3.0)
#define PACK_ROPE_SPATIAL_SCALE 32.0
static const int k_frames_per_latent[5] = {1, 4, 4, 4, 4};

/* numpy's pairwise summation (numpy/_core/src/umath/loops_utils.h : pairwise_sum).
 * The three regimes matter: under 8 elements it is a plain loop; up to 128 it walks eight
 * accumulators; above that it splits at a multiple of 8. Getting this wrong changes the last ulp
 * from 16 latent frames onward. */
double wubumm_h3_pack_pairwise_sum(const double *values, int n)
{
    if (n < 8) {
        double res = 0.0;
        for (int i = 0; i < n; i++) res += values[i];
        return res;
    }
    if (n <= 128) {
        double r0 = values[0], r1 = values[1], r2 = values[2], r3 = values[3];
        double r4 = values[4], r5 = values[5], r6 = values[6], r7 = values[7];
        int i = 8;
        for (; i < n - (n % 8); i += 8) {
            r0 += values[i + 0];
            r1 += values[i + 1];
            r2 += values[i + 2];
            r3 += values[i + 3];
            r4 += values[i + 4];
            r5 += values[i + 5];
            r6 += values[i + 6];
            r7 += values[i + 7];
        }
        for (; i < n; i++) r0 += values[i]; /* numpy folds the tail into r0 */
        return ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
    }
    int n2 = n / 2;
    n2 -= n2 % 8;
    return wubumm_h3_pack_pairwise_sum(values, n2) +
           wubumm_h3_pack_pairwise_sum(values + n2, n - n2);
}

/* np.linspace(start, stop, num, endpoint=False) * 32, in that order:
 * step = (stop - start) / num;  y[i] = start + i * step;  y *= 32 */
int wubumm_h3_pack_spatial_grid(int dim, int patch, double sqrt_area, double *out)
{
    int num = dim / patch;
    if (num <= 0) return -1;
    double ratio = (double)dim / sqrt_area;
    double left = (1.0 - ratio) / 2.0;
    double stop = left + ratio;
    double step = (stop - left) / (double)num;
    for (int i = 0; i < num; i++) out[i] = ((double)i * step + left) * PACK_ROPE_SPATIAL_SCALE;
    return num;
}

/* _temporal_position_grid: origin + [0, cumsum(spans)[:-1]] where spans[i] = 5/3 * (1,4,4,4,4)[i%5]. */
int wubumm_h3_pack_temporal_grid(int num_latent_frames, double origin, double *out)
{
    if (num_latent_frames <= 0) return -1;
    out[0] = origin;
    double acc = 0.0; /* torch.cumsum is a running prefix sum, not pairwise */
    for (int i = 1; i < num_latent_frames; i++) {
        acc += PACK_ROPE_FRAME_RESCALE * (double)k_frames_per_latent[(i - 1) % 5];
        out[i] = origin + acc;
    }
    return num_latent_frames;
}

/* The "last" keyframe anchor: numpy sums the entire span array pairwise, then subtracts one rescale. */
static double pack_last_anchor(int num_latent_frames, int num_text_tokens)
{
    double *spans = (double *)malloc((size_t)num_latent_frames * sizeof(double));
    if (!spans) return NAN;
    for (int i = 0; i < num_latent_frames; i++)
        spans[i] = PACK_ROPE_FRAME_RESCALE * (double)k_frames_per_latent[i % 5];
    double total = wubumm_h3_pack_pairwise_sum(spans, num_latent_frames);
    free(spans);
    return (double)num_text_tokens + total - PACK_ROPE_FRAME_RESCALE;
}

void wubumm_h3_pack_free(wubumm_h3_pack_outputs *out)
{
    if (!out) return;
    free(out->position_ids);
    free(out->token_tags);
    free(out->video_indices);
    free(out->audio_indices);
    free(out->text_indices);
    memset(out, 0, sizeof(*out));
}

int wubumm_h3_pack_build(const wubumm_h3_pack_inputs *in, wubumm_h3_pack_outputs *out)
{
    if (!in || !out) return -1;
    memset(out, 0, sizeof(*out));

    const int n_text = in->num_text_tokens;
    const int frames = in->num_latent_frames;
    const int audio_lat = in->num_audio_latents;
    const int channels = in->audio_channels;
    if (n_text < 0 || frames <= 0 || audio_lat <= 0 || channels <= 0) return -1;
    if (in->latent_height <= 0 || in->latent_width <= 0) return -1;
    if (in->patch_h <= 0 || in->patch_w <= 0) return -1;
    if (in->num_keyframes < 0 || in->num_keyframes > 2) return -1;
    if (in->num_keyframes > 0 && !in->keyframe_anchors) return -1;

    const int rows_per_frame = (in->latent_height / in->patch_h) * (in->latent_width / in->patch_w);
    if (rows_per_frame <= 0) return -1;

    const int n_cond = in->num_keyframes * rows_per_frame;
    const int n_audio_rows = audio_lat * channels;
    const int n_video_target = frames * rows_per_frame;
    const int seq = n_text + n_cond + n_audio_rows + n_video_target;

    const int cond_start = n_text;
    const int audio_start = cond_start + n_cond;
    const int video_start = audio_start + n_audio_rows;

    out->position_ids = (double *)calloc((size_t)seq * 3, sizeof(double));
    out->token_tags = (int *)calloc((size_t)seq, sizeof(int));
    out->video_indices = (int *)malloc((size_t)(n_cond + n_video_target) * sizeof(int));
    out->audio_indices = (int *)malloc((size_t)n_audio_rows * sizeof(int));
    out->text_indices = (int *)malloc((size_t)(n_text > 0 ? n_text : 1) * sizeof(int));
    double *height_grid = (double *)malloc((size_t)(in->latent_height / in->patch_h) * sizeof(double));
    double *width_grid = (double *)malloc((size_t)(in->latent_width / in->patch_w) * sizeof(double));
    double *frame_grid = (double *)malloc((size_t)rows_per_frame * 2 * sizeof(double));
    double *temporal = (double *)malloc((size_t)frames * sizeof(double));
    if (!out->position_ids || !out->token_tags || !out->video_indices || !out->audio_indices ||
        !out->text_indices || !height_grid || !width_grid || !frame_grid || !temporal) {
        free(height_grid);
        free(width_grid);
        free(frame_grid);
        free(temporal);
        wubumm_h3_pack_free(out);
        return -1;
    }

    out->seq_len = seq;
    out->n_video = n_cond + n_video_target;
    out->n_audio = n_audio_rows;
    out->n_text = n_text;
    out->num_condition_rows = n_cond;
    out->num_condition_audio_rows = 0;

    /* 1. spatial + temporal grids, in the reference's float64 arithmetic */
    const double sqrt_area = sqrt((double)in->latent_height * (double)in->latent_width);
    const int nh = wubumm_h3_pack_spatial_grid(in->latent_height, in->patch_h, sqrt_area, height_grid);
    const int nw = wubumm_h3_pack_spatial_grid(in->latent_width, in->patch_w, sqrt_area, width_grid);
    if (nh <= 0 || nw <= 0 || nh * nw != rows_per_frame) {
        free(height_grid);
        free(width_grid);
        free(frame_grid);
        free(temporal);
        wubumm_h3_pack_free(out);
        return -1;
    }
    for (int h = 0; h < nh; h++)
        for (int w = 0; w < nw; w++) {
            frame_grid[(h * nw + w) * 2 + 0] = height_grid[h];
            frame_grid[(h * nw + w) * 2 + 1] = width_grid[w];
        }
    (void)wubumm_h3_pack_temporal_grid(frames, (double)n_text, temporal);

    double *pos = out->position_ids;

    /* 2. text rows: t = row index, h = w = 0 (text length shifts the media clock) */
    for (int i = 0; i < n_text; i++) {
        pos[i * 3 + 0] = (double)i;
        out->token_tags[i] = in->text_token_tags ? (int)in->text_token_tags[i]
                                                 : WUBUMM_H3_PACK_TAG_TEXT;
        out->text_indices[i] = i;
    }

    /* 3. keyframe condition rows: one anchor time per block, the frame grid for h,w */
    for (int k = 0; k < in->num_keyframes; k++) {
        const char *anchor = in->keyframe_anchors[k];
        double anchor_time;
        if (anchor && strcmp(anchor, "first") == 0) {
            anchor_time = (double)n_text;
        } else if (anchor && strcmp(anchor, "last") == 0) {
            anchor_time = pack_last_anchor(frames, n_text);
            if (isnan(anchor_time)) {
                free(height_grid);
                free(width_grid);
                free(frame_grid);
                free(temporal);
                wubumm_h3_pack_free(out);
                return -1;
            }
        } else {
            free(height_grid);
            free(width_grid);
            free(frame_grid);
            free(temporal);
            wubumm_h3_pack_free(out);
            return -1;
        }
        for (int r = 0; r < rows_per_frame; r++) {
            const int row = cond_start + k * rows_per_frame + r;
            pos[row * 3 + 0] = anchor_time;
            pos[row * 3 + 1] = frame_grid[r * 2 + 0];
            pos[row * 3 + 2] = frame_grid[r * 2 + 1];
            out->token_tags[row] = in->video_tag;
            out->video_indices[k * rows_per_frame + r] = row;
        }
    }

    /* 4. audio rows: channel-major, one rotary unit per latent, pinned to the width extremes */
    for (int c = 0; c < channels; c++) {
        const double w_coord = (c == 0) ? width_grid[0] : width_grid[nw - 1];
        for (int j = 0; j < audio_lat; j++) {
            const int row = audio_start + c * audio_lat + j;
            pos[row * 3 + 0] = (double)n_text + (double)j;
            pos[row * 3 + 1] = 0.0;
            pos[row * 3 + 2] = w_coord;
            out->token_tags[row] = in->audio_tag;
            out->audio_indices[c * audio_lat + j] = row;
        }
    }

    /* 5. target video rows: the non-uniform temporal grid, the frame grid per row */
    for (int f = 0; f < frames; f++) {
        for (int r = 0; r < rows_per_frame; r++) {
            const int row = video_start + f * rows_per_frame + r;
            pos[row * 3 + 0] = temporal[f];
            pos[row * 3 + 1] = frame_grid[r * 2 + 0];
            pos[row * 3 + 2] = frame_grid[r * 2 + 1];
            out->token_tags[row] = in->video_tag;
            out->video_indices[n_cond + f * rows_per_frame + r] = row;
        }
    }

    free(height_grid);
    free(width_grid);
    free(frame_grid);
    free(temporal);
    return 0;
}
