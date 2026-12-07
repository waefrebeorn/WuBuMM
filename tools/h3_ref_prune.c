/* h3_ref_prune.c — CodecOPSD-style codec pruning for reference conditioning (G1).
 *
 * Decides which reference tokens (32x32 px, one per VAE token frame) the DiT keeps, by
 * re-encoding the reference pixels with x264 exactly as CodecOPSD does (settings from
 * src/codecopsd/configs/codec_pruning.yaml, Boyang Wang et al. -- cite them if you reuse):
 *   video: preset ultrafast, crf 33, gop 250, keep if motion >= 5.0px*sqrt(HW/(480*640))
 *          or mean|resid| > 1.0; priority drop to a share (lam=1, select=max).
 *   image: preset superfast, crf 35, gop 1, motion 4.0, residual 1.5*sqrt(1024/max(1024,min(H,W))).
 * Token frames follow the MiniMax-H3 VAE grouping (17-px clips: 1 then 4x4 frames).
 * Priority: score = rank(res) * (1 + rank(motion)) (percentile ranks, ties at mean rank),
 * keep the top max(1, round((1-drop)*n)) by score, earlier tokens win ties.
 *
 * Implementation difference from the reference (documented, unavoidable here): the upstream
 * reader is a patched-FFmpeg binary (Linux-only) returning encoder MVs + IDCT-domain
 * residuals. This tool approximates the same two signals with stock ffmpeg + own block
 * matching: motion = SAD block-match vectors on luma (zero-preferring, biased), residual =
 * mean |orig_luma - decoded_luma| per token. Thresholds, grouping, ranks and the priority
 * rule are byte-identical to codec.py; expect mask agreement in the large, not bit-exact.
 * Residual direction is conservative (extra keeps, never extra drops beyond priority rule).
 *
 * Usage: h3_ref_prune <pixels.f32> <F> <H> <W> <image|video> <drop|- > <mask_out.u8>
 *   pixels.f32: [F,3,H,W] float in [0,1] (the VAE encoder's input layout). H,W % 32 == 0.
 *   drop: share to drop for video priority drop (e.g. 0.7); "-" = threshold decision only.
 * Env: H3_FFMPEG (default "ffmpeg"), H3_PRUNE_MVBIAS (block-match bias, default 16).
 * Output: u8 [LT, H/32, W/32] keep flags (1=keep), t-major; at least one token kept.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#ifdef _WIN32
#include <process.h>
#define PRUNE_PID() _getpid()
#else
#include <unistd.h>
#define PRUNE_PID() getpid()
#endif

static void die(const char *m) { fprintf(stderr, "FATAL: %s\n", m); exit(2); }

/* percentile ranks in [0,1], ties at their mean rank (mirrors codec.py _rank) */
static void ranks(const float *x, int n, float *out) {
    memset(out, 0, (size_t)n * sizeof(float));
    if (n <= 1) return;
    float mn = x[0], mx = x[0];
    for (int i = 1; i < n; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    if (mx == mn) return;
    int *order = malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) order[i] = i;
    int *tmp = malloc((size_t)n * sizeof(int));
    /* mergesort order[] by x value, stable */
    for (int width = 1; width < n; width *= 2) {
        for (int lo = 0; lo < n; lo += 2 * width) {
            int mid = lo + width < n ? lo + width : n;
            int hi = lo + 2 * width < n ? lo + 2 * width : n;
            int i = lo, j = mid, k = lo;
            while (i < mid && j < hi) tmp[k++] = (x[order[i]] <= x[order[j]]) ? order[i++] : order[j++];
            while (i < mid) tmp[k++] = order[i++];
            while (j < hi) tmp[k++] = order[j++];
        }
        memcpy(order, tmp, (size_t)n * sizeof(int));
    }
    free(tmp);
    /* mean ranks for tie groups */
    float *rk = malloc((size_t)n * sizeof(float));
    for (int i = 0; i < n; ) {
        int j = i;
        while (j + 1 < n && x[order[j + 1]] == x[order[i]]) j++;
        float mr = (float)(i + j) / 2.0f;
        for (int t = i; t <= j; t++) rk[order[t]] = mr;
        i = j + 1;
    }
    for (int i = 0; i < n; i++) out[i] = rk[i] / (float)(n - 1);
    free(rk); free(order);
}

int main(int argc, char **argv) {
    if (argc < 8) {
        fprintf(stderr, "usage: %s <pixels.f32> <F> <H> <W> <image|video> <drop|-> <mask_out.u8>\n", argv[0]);
        return 2;
    }
    const char *pix_path = argv[1];
    int F = atoi(argv[2]), H = atoi(argv[3]), W = atoi(argv[4]);
    const char *kind = argv[5];
    const char *drop_s = argv[6];
    const char *out_path = argv[7];
    if (F < 1 || H <= 0 || W <= 0 || (H % 32) || (W % 32))
        die("H,W must be positive multiples of 32 (one token = 32px)");
    int is_video = strcmp(kind, "video") == 0;
    if (!is_video && strcmp(kind, "image")) die("kind must be image|video");
    float drop = -1.0f;
    if (strcmp(drop_s, "-")) {
        drop = atof(drop_s);
        if (!(drop > 0.0f && drop < 1.0f)) die("drop must be in (0,1) or -");
        if (!is_video) fprintf(stderr, "note: drop ignored for image kind (threshold decision only)\n");
    }
    float mvbias = getenv("H3_PRUNE_MVBIAS") ? atof(getenv("H3_PRUNE_MVBIAS")) : 16.0f;

    /* load pixels [F,3,H,W] in [0,1] */
    float *pix = malloc((size_t)F * 3 * H * W * sizeof(float));
    FILE *fp = fopen(pix_path, "rb");
    if (!fp) die("cannot open pixels file");
    if (fread(pix, sizeof(float), (size_t)F * 3 * H * W, fp) != (size_t)F * 3 * H * W) die("pixels file short");
    fclose(fp);

    /* synth token-frame groups (MiniMax-H3: clip=17, step=4) */
    int starts[8192], nstarts = 0;
    for (int s = 0; s < F; s += 17) {
        starts[nstarts++] = s;
        for (int f = s + 1; f < s + 17 && f < F; f += 4) starts[nstarts++] = f;
    }
    const int LT = nstarts, LH = H / 32, LW = W / 32;
    const int ntok = LT * LH * LW;
    fprintf(stderr, "h3_ref_prune: F=%d %dx%d kind=%s drop=%s -> token frames=%d grid=%dx%d tokens=%d\n",
            F, H, W, kind, drop_s, LT, LH, LW, ntok);

    /* rgb24 + orig luma (BT601 limited, as ffmpeg's rgb->yuv444 conversion) */
    uint8_t *rgb = malloc((size_t)F * H * W * 3);
    uint8_t *luma = malloc((size_t)F * H * W);
    for (int f = 0; f < F; f++) {
        const float *fr = pix + (size_t)f * 3 * H * W;
        for (int i = 0; i < H * W; i++) {
            float r = fr[i], g = fr[H * W + i], b = fr[2 * H * W + i];
            if (r < 0) r = 0; if (r > 1) r = 1;
            if (g < 0) g = 0; if (g > 1) g = 1;
            if (b < 0) b = 0; if (b > 1) b = 1;
            uint8_t *o = rgb + ((size_t)f * H * W + i) * 3;
            o[0] = (uint8_t)lrintf(r * 255.0f);
            o[1] = (uint8_t)lrintf(g * 255.0f);
            o[2] = (uint8_t)lrintf(b * 255.0f);
            /* ffmpeg's rgb24->yuv444p default here is FULL range (verified: RGB128 -> Y128),
             * so orig luma is full-range BT.601 to match the decoded plane. */
            float y = 0.299f * o[0] + 0.587f * o[1] + 0.114f * o[2];
            luma[(size_t)f * H * W + i] = (uint8_t)lrintf(y);
        }
    }
    free(pix);

    /* x264 encode then decode to gray, via temp files + system ffmpeg */
    const char *ffmpeg = getenv("H3_FFMPEG") ? getenv("H3_FFMPEG") : "ffmpeg";
    char raw_path[512], mp4_path[512], gry_path[512];
    /* relative names + forward slashes: Windows system() cmd quoting breaks on mixed separators */
    snprintf(raw_path, sizeof raw_path, "h3prune_%d.raw", (int)PRUNE_PID());
    snprintf(mp4_path, sizeof mp4_path, "h3prune_%d.mp4", (int)PRUNE_PID());
    snprintf(gry_path, sizeof gry_path, "h3prune_%d.gray", (int)PRUNE_PID());
    FILE *fr_ = fopen(raw_path, "wb");
    if (!fr_) die("cannot create temp raw file (check TMPDIR)");
    fwrite(rgb, 1, (size_t)F * H * W * 3, fr_);
    fclose(fr_);
    const char *preset = is_video ? "ultrafast" : "superfast";
    const char *crf = is_video ? "33" : "35";
    int gop = is_video ? 250 : 1;
    int threads = (H + 15) / 16 / 2; if (threads < 1) threads = 1;
    char cmd[2048];
    snprintf(cmd, sizeof cmd,
        "%s -y -v error -f rawvideo -pix_fmt rgb24 -s %dx%d -r 16 -i %s -an -c:v libx264 "
        "-preset %s -crf %s -g %d -threads %d -pix_fmt yuv444p "
        "-x264-params keyint=%d:min-keyint=%d:scenecut=0:bframes=0:ref=1:aq-mode=0 %s",
        ffmpeg, W, H, raw_path, preset, crf, gop, threads, gop, gop, mp4_path);
    fprintf(stderr, "h3_ref_prune: encode: %s\n", cmd);
    if (system(cmd)) die("ffmpeg encode failed");
    snprintf(cmd, sizeof cmd, "%s -y -v error -i %s -f rawvideo -pix_fmt gray %s",
             ffmpeg, mp4_path, gry_path);
    if (system(cmd)) die("ffmpeg decode failed");
    uint8_t *dec = malloc((size_t)F * H * W);
    FILE *fd_ = fopen(gry_path, "rb");
    if (!fd_ || fread(dec, 1, (size_t)F * H * W, fd_) != (size_t)F * H * W) die("decoded gray short");
    fclose(fd_);
    remove(raw_path); remove(mp4_path); remove(gry_path);

    /* per-MB motion (SAD block match on orig luma) + residual sums */
    const int MBW = W / 16, MBH = H / 16;
    float *mb_motion2 = calloc((size_t)F * MBW * MBH, sizeof(float));  /* dx^2+dy^2 */
    float *mb_resid = calloc((size_t)F * MBW * MBH, sizeof(float));    /* sum |orig-dec| */
    for (int f = 0; f < F; f++) {
        const uint8_t *cur = luma + (size_t)f * H * W;
        const uint8_t *decd = dec + (size_t)f * H * W;
        const uint8_t *prev = f > 0 ? luma + (size_t)(f - 1) * H * W : NULL;
        for (int my = 0; my < MBH; my++)
            for (int mx = 0; mx < MBW; mx++) {
                float rs = 0;
                for (int y = 0; y < 16; y++)
                    for (int x = 0; x < 16; x++) {
                        int d = (int)cur[(my * 16 + y) * W + mx * 16 + x] - (int)decd[(my * 16 + y) * W + mx * 16 + x];
                        rs += d < 0 ? -d : d;
                    }
                mb_resid[((size_t)f * MBH + my) * MBW + mx] = rs;
                if (!prev) continue;
                /* SAD block match, subsampled 2x2; zero-preferring via mv bias */
                float best = 1e30f; int bdx = 0, bdy = 0;
                for (int stage = 0; stage < 2; stage++) {
                    int lim = stage == 0 ? 16 : 1;
                    int step = stage == 0 ? 2 : 1;
                    int cx = stage == 0 ? 0 : bdx, cy = stage == 0 ? 0 : bdy;
                    for (int dy = -lim; dy <= lim; dy += step)
                        for (int dx = -lim; dx <= lim; dx += step) {
                            int vx = cx + dx, vy = cy + dy;
                            if (stage == 1 && (dx < -1 || dx > 1 || dy < -1 || dy > 1)) continue;
                            int sx = mx * 16 + vx, sy = my * 16 + vy;
                            if (sx < 0 || sy < 0 || sx + 16 > W || sy + 16 > H) continue;
                            float sad = 0;
                            for (int y = 0; y < 16; y += 2)
                                for (int x = 0; x < 16; x += 2) {
                                    int d = (int)cur[(my * 16 + y) * W + mx * 16 + x]
                                          - (int)prev[(sy + y) * W + sx + x];
                                    sad += d < 0 ? -d : d;
                                }
                            float cost = sad + mvbias * (float)(abs(vx) + abs(vy));
                            if (cost < best) { best = cost; bdx = vx; bdy = vy; }
                        }
                }
                mb_motion2[((size_t)f * MBH + my) * MBW + mx] = (float)(bdx * bdx + bdy * bdy);
            }
    }
    free(luma); free(dec); free(rgb);

    /* token signals: max over group frames & 2x2 MBs */
    float *tok_motion = malloc((size_t)ntok * sizeof(float));
    float *tok_res = malloc((size_t)ntok * sizeof(float));
    for (int gi = 0; gi < LT; gi++) {
        int f0 = starts[gi];
        int f1 = (gi + 1 < LT) ? starts[gi + 1] : F;
        for (int ty = 0; ty < LH; ty++)
            for (int tx = 0; tx < LW; tx++) {
                float mm = 0, mr = 0;
                for (int f = f0; f < f1; f++)
                    for (int my = ty * 2; my < ty * 2 + 2; my++)
                        for (int mx = tx * 2; mx < tx * 2 + 2; mx++) {
                            float m2 = mb_motion2[((size_t)f * MBH + my) * MBW + mx];
                            if (m2 > mm) mm = m2;
                            mr += mb_resid[((size_t)f * MBH + my) * MBW + mx];
                        }
                /* residual: max per-frame token sum / 1024 (per-frame sums recomputed below) */
                float best_r = 0;
                for (int f = f0; f < f1; f++) {
                    float s = 0;
                    for (int my = ty * 2; my < ty * 2 + 2; my++)
                        for (int mx = tx * 2; mx < tx * 2 + 2; mx++)
                            s += mb_resid[((size_t)f * MBH + my) * MBW + mx];
                    if (s > best_r) best_r = s;
                }
                (void)mr;
                int ti = (gi * LH + ty) * LW + tx;
                tok_motion[ti] = sqrtf(mm);
                tok_res[ti] = best_r / 1024.0f;
            }
    }
    free(mb_motion2); free(mb_resid);

    /* threshold decision (mirrors codec.py _threshold) */
    const float motion_px = is_video ? 5.0f : 4.0f;
    float res_thr = is_video ? 1.0f : 1.5f;
    if (!is_video) {
        float ss = (float)(H < W ? H : W);
        float s0 = 1024.0f;
        if (ss > s0) res_thr *= sqrtf(s0 / ss);
    }
    const float mot_thr = motion_px * sqrtf((float)H * (float)W / (480.0f * 640.0f));
    uint8_t *keep = malloc(ntok);
    int nfloor = 0;
    for (int i = 0; i < ntok; i++) {
        keep[i] = (tok_motion[i] >= mot_thr || tok_res[i] > res_thr) ? 1 : 0;
        nfloor += keep[i];
    }
    fprintf(stderr, "h3_ref_prune: thresholds motion>=%.4f residual>%.4f -> floor keeps %d/%d\n",
            mot_thr, res_thr, nfloor, ntok);

    if (is_video && drop > 0.0f) {
        float floor_drop = 1.0f - (float)nfloor / (float)ntok;
        if (floor_drop >= drop) {
            fprintf(stderr, "h3_ref_prune: select=max keeps floor decision (drops %.3f >= %.3f)\n",
                    floor_drop, drop);
        } else {
            float *rr = malloc((size_t)ntok * sizeof(float));
            float *rm = malloc((size_t)ntok * sizeof(float));
            float *score = malloc((size_t)ntok * sizeof(float));
            ranks(tok_res, ntok, rr);
            ranks(tok_motion, ntok, rm);
            for (int i = 0; i < ntok; i++) score[i] = rr[i] * (1.0f + rm[i]);
            int k = (int)lrintf((1.0f - drop) * (float)ntok);
            if (k < 1) k = 1;
            /* top-k by score desc, stable (earlier token wins ties): partial selection */
            int *idx = malloc((size_t)ntok * sizeof(int));
            for (int i = 0; i < ntok; i++) idx[i] = i;
            for (int a = 0; a < k; a++) {
                int best = a;
                for (int b = a + 1; b < ntok; b++)
                    if (score[idx[b]] > score[idx[best]]) best = b;  /* strict: earlier keeps ties */
                int t_ = idx[a]; idx[a] = idx[best]; idx[best] = t_;
            }
            memset(keep, 0, ntok);
            for (int a = 0; a < k; a++) keep[idx[a]] = 1;
            free(rr); free(rm); free(score); free(idx);
            fprintf(stderr, "h3_ref_prune: priority drop %.2f -> keeps %d/%d\n", drop, k, ntok);
        }
    }
    int nkept = 0;
    for (int i = 0; i < ntok; i++) nkept += keep[i];
    if (!nkept) { keep[0] = 1; nkept = 1; fprintf(stderr, "h3_ref_prune: all dropped -> keeping token 0\n"); }

    FILE *fo = fopen(out_path, "wb");
    if (!fo) die("cannot open mask output");
    fwrite(keep, 1, ntok, fo);
    fclose(fo);
    fprintf(stderr, "h3_ref_prune: wrote %d keep flags (%d kept, %.1f%%) -> %s\n",
            ntok, nkept, 100.0 * nkept / ntok, out_path);
    return 0;
}
