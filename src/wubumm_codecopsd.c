/* wubumm_codecopsd.c — see wubumm_codecopsd.h. C11, no globals, no codec dependency.
 *
 * Ported from D:/engines/tela/native/src/engine/codecopsd.cpp:
 *   frame_groups()      -> codecopsd_frame_groups
 *   threshold_mask()    -> codecopsd_threshold_mask
 *   percentile_rank()   -> codecopsd_percentile_rank
 *   pool_signals()      -> codecopsd_pool
 *   minmax_normalize()  -> codecopsd_minmax_normalize
 */
#include "wubumm_codecopsd.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

int codecopsd_frame_groups(int num_frames, int *out, int out_cap)
{
    if (num_frames <= 0 || !out || out_cap <= 0) return -1;
    int n = 0;
    for (int s = 0; s < num_frames; s += CODECOPSD_CLIP) {
        if (n >= out_cap) return -1;
        out[n++] = s;
        const int lim = (s + CODECOPSD_CLIP < num_frames) ? s + CODECOPSD_CLIP : num_frames;
        for (int f = s + 1; f < lim; f += CODECOPSD_GROUP_STEP) {
            if (n >= out_cap) return -1;
            out[n++] = f;
        }
    }
    return n;
}

int codecopsd_pool(const codecopsd_planes *planes_per_frame, int n_frames,
                   const int *starts, int t_tok, int h_tok, int w_tok,
                   float *motion_tok, float *res_tok)
{
    if (!planes_per_frame || !starts || !motion_tok || !res_tok) return -1;
    if (n_frames <= 0 || t_tok <= 0 || h_tok <= 0 || w_tok <= 0) return -1;

    const int mb_h = h_tok * 2, mb_w = w_tok * 2;
    const float token_px = (float)CODECOPSD_TOKEN_PX * (float)CODECOPSD_TOKEN_PX;

    for (int g = 0; g < t_tok; g++) {
        const int f0 = starts[g];
        const int f1 = (g + 1 < t_tok) ? starts[g + 1] : n_frames;
        if (f0 < 0 || f1 > n_frames || f0 >= f1) return -1;

        for (int ty = 0; ty < h_tok; ty++) {
            for (int tx = 0; tx < w_tok; tx++) {
                int32_t max_m2 = 0, max_r = 0;

                for (int f = f0; f < f1; f++) {
                    const codecopsd_planes *p = &planes_per_frame[f];
                    int32_t fm2 = 0, fr = 0;

                    for (int dy = 0; dy < 2; dy++) {
                        for (int dx = 0; dx < 2; dx++) {
                            const size_t idx = ((size_t)f * (size_t)mb_h + (size_t)(2 * ty + dy))
                                                   * (size_t)mb_w + (size_t)(2 * tx + dx);
                            (void)idx; /* hold the reference's indexing form; arrays are per-frame below */
                            const size_t mi = (size_t)(2 * ty + dy) * (size_t)mb_w + (size_t)(2 * tx + dx);
                            if (p->skip && p->skip[mi]) continue;   /* predicted: contributes nothing */
                            if (p->motion && p->motion[mi] > fm2) fm2 = p->motion[mi];
                            if (p->res) fr += p->res[mi];
                        }
                    }
                    if (fm2 > max_m2) max_m2 = fm2;
                    if (fr  > max_r)  max_r  = fr;
                }

                const size_t o = ((size_t)g * (size_t)h_tok + (size_t)ty) * (size_t)w_tok + (size_t)tx;
                motion_tok[o] = sqrtf((float)max_m2);
                res_tok[o]    = (float)max_r / token_px;
            }
        }
    }
    return 0;
}

int codecopsd_threshold_mask(const float *motion_tok, const float *res_tok, size_t n,
                             const codecopsd_thresh *t, int h, int w, uint8_t *keep)
{
    if (!motion_tok || !res_tok || !t || !keep || n == 0) return -1;
    if (h <= 0 || w <= 0) return -1;

    const float tau_m = t->motion_px * t->scale *
                        sqrtf((float)h * (float)w / (480.0f * 640.0f));

    double r_thresh = (double)t->residual * (double)t->scale;
    if (t->residual_short_side > 0.0) {
        const int short_side = (h < w) ? h : w;
        const double denom = (t->residual_short_side > (double)short_side)
                                 ? t->residual_short_side : (double)short_side;
        r_thresh *= sqrt((double)t->residual_short_side / denom);
    }
    const float tau_r = (float)r_thresh;

    for (size_t i = 0; i < n; i++)
        keep[i] = (motion_tok[i] >= tau_m || res_tok[i] > tau_r) ? 1u : 0u;
    return 0;
}

/* Self-contained merge sort over (value, index) pairs: no qsort_r portability games and no
 * file-scope state, so the module stays pure C11 and reentrant. */
typedef struct { float v; size_t i; } rank_pair;

static void merge_sort_pairs(rank_pair *a, rank_pair *tmp, size_t n)
{
    if (n < 2) return;
    const size_t mid = n / 2;
    merge_sort_pairs(a, tmp, mid);
    merge_sort_pairs(a + mid, tmp, n - mid);

    size_t i = 0, j = mid, k = 0;
    while (i < mid && j < n) {
        if (a[i].v <= a[j].v) tmp[k++] = a[i++];
        else                  tmp[k++] = a[j++];
    }
    while (i < mid) tmp[k++] = a[i++];
    while (j < n)   tmp[k++] = a[j++];
    memcpy(a, tmp, n * sizeof *a);
}

int codecopsd_percentile_rank(const float *values, size_t n, float *out)
{
    if (!values || !out) return -1;
    if (n == 0) return 0;
    if (n == 1) { out[0] = 0.0f; return 0; }

    float lo = values[0], hi = values[0];
    for (size_t i = 1; i < n; i++) {
        if (values[i] < lo) lo = values[i];
        if (values[i] > hi) hi = values[i];
    }
    if (lo == hi) { memset(out, 0, n * sizeof(float)); return 0; }

    rank_pair *a = malloc(n * sizeof *a);
    rank_pair *tmp = malloc(n * sizeof *tmp);
    if (!a || !tmp) { free(a); free(tmp); return -1; }
    for (size_t i = 0; i < n; i++) { a[i].v = values[i]; a[i].i = i; }

    merge_sort_pairs(a, tmp, n);

    const float denom = (float)(n - 1);
    size_t i0 = 0;
    while (i0 < n) {
        size_t i1 = i0 + 1;
        while (i1 < n && a[i1].v == a[i0].v) i1++;
        const float mean_rank = ((float)i0 + (float)(i1 - i0 - 1) * 0.5f) / denom;
        for (size_t k = i0; k < i1; k++) out[a[k].i] = mean_rank;
        i0 = i1;
    }
    free(a);
    free(tmp);
    return 0;
}

void codecopsd_minmax_normalize(float *v, size_t n)
{
    if (!v || n == 0) return;
    float lo = v[0], hi = v[0];
    for (size_t i = 1; i < n; i++) {
        if (v[i] < lo) lo = v[i];
        if (v[i] > hi) hi = v[i];
    }
    const float span = hi - lo;
    if (span > 1e-12f) {
        for (size_t i = 0; i < n; i++) v[i] = (v[i] - lo) / span;
    } else {
        memset(v, 0, n * sizeof(float));
    }
}

size_t codecopsd_kept_count(const uint8_t *keep, size_t n)
{
    if (!keep) return 0;
    size_t k = 0;
    for (size_t i = 0; i < n; i++) if (keep[i]) k++;
    return k;
}

double codecopsd_drop_rate(const uint8_t *keep, size_t n)
{
    if (!keep || n == 0) return 0.0;
    return 1.0 - (double)codecopsd_kept_count(keep, n) / (double)n;
}
