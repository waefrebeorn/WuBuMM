/* h3vk2_dwd.c -- Decoding Without a Decoder pixel head. C11, no globals, one implementation per op.
 *
 * Reference: lakonlab/models/architectures/dwd_head.py
 *   _unpack_and_repatch        -> dwd_unpack_repatch
 *   ConvRefiner.forward        -> dwd_forward (refiner branch)
 *   DWDHeadMixin.forward_dwd_head -> dwd_forward
 *   RGBColorEncoder.decode     -> dwd_color_decode
 *
 * Layouts follow the reference exactly: pixels are NCHW inside the head and come back as
 * (channels, frames, H, W); tokens are (frames*h*w, inner_dim).
 */
#include "h3vk2_dwd.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef DWD_DEBUG_DUMP
#include <stdlib.h>
static void dwd_dump(const char *name, const float *p, size_t n) {
    const char *d = getenv("DWD_DUMP_DIR");
    if (!d || !p) return;
    char path[768];
    snprintf(path, sizeof path, "%s/%s.f32", d, name);
    FILE *f = fopen(path, "wb");
    if (f) { fwrite(p, sizeof(float), n, f); fclose(f); }
}
#else
#define dwd_dump(name, p, n) ((void)0)
#endif

#define DWD_MAX_RES 8
#define DWD_MAX_DIM 4096

struct dwd_res {
    const float *w1, *b1, *w2, *b2;
    int ch;
};

struct h3vk2_dwd {
    dwd_cfg cfg;
    int     proj, ch, nres, rpatch;
    int     lin_out, lin_first_out;
    int     exp_shape[3], exp_first[3];
    float   feature_scale;

    const float *w_lin, *b_lin, *w_lin_first, *b_lin_first;
    const float *w_fdown;
    const float *w_fexp, *w_fexp_first;
    const float *w_pemb, *b_pemb;
    const float *w_out, *b_out;
    struct dwd_res res[DWD_MAX_RES];
};

void dwd_cfg_defaults(dwd_cfg *c) {
    memset(c, 0, sizeof *c);
    c->pixel_channels = 3;
    c->patch[0] = c->patch[1] = c->patch[2] = 2;
    c->proj_channels = 128;
    c->channels = 32;
    c->num_res_blocks = 2;
    c->refiner_patch = 2;
    c->linear_head = 1;
    c->color_mean[0] = -0.03f; c->color_mean[1] = -0.088f; c->color_mean[2] = -0.188f;
    c->color_std[0] = 0.458f;  c->color_std[1] = 0.448f;   c->color_std[2] = 0.45f;
}

static int prod3(const int a[3]) { return a[0] * a[1] * a[2]; }

static int is_first_frame(int i, int period) {
    return period ? (i % period == 0) : (i == 0);
}

static float *xcalloc(size_t n) { return (float *)calloc(n ? n : 1, sizeof(float)); }

/* ---- pure geometry ---------------------------------------------------------------- */

void dwd_pixel_shuffle(const float *src, int n, int c, int H, int W, int r, float *dst) {
    /* (n, c*r*r, H, W) -> (n, c, H*r, W*r), PixelShuffle ordering. */
    for (int b = 0; b < n; b++) {
        const float *s = src + (size_t)b * c * r * r * H * W;
        float *d = dst + (size_t)b * c * (H * r) * (W * r);
        for (int ch = 0; ch < c; ch++)
            for (int oy = 0; oy < H * r; oy++)
                for (int ox = 0; ox < W * r; ox++) {
                    int sy = oy / r, sx = ox / r;
                    int sub = (oy % r) * r + (ox % r);
                    d[((size_t)ch * (H * r) + oy) * (W * r) + ox] =
                        s[((size_t)(ch * r * r + sub) * H + sy) * W + sx];
                }
    }
}

void dwd_unpack_repatch(const float *src, int t, int h, int w, int channels,
                        const int patch[3], int dst_patch, float *dst) {
    /* tokens (t, h, w, oc*st*sh*sw) -> pixels (t*st, oc*d^2, h*sh/d, w*sw/d), d = dst_patch.
     * Written out index by index instead of reproducing the reference's two permute calls, because a
     * permute is where a port silently transposes. src/dst are both C-contiguous. */
    const int st = patch[0], sh = patch[1], sw = patch[2], d = dst_patch;
    const int rh = sh / d, rw = sw / d;
    const int oc = channels / (st * sh * sw);
    const int tgt_c = oc * d * d;
    const int OH = h * rh, OW = w * rw;

    for (int ti = 0; ti < t; ti++)
        for (int s = 0; s < st; s++)
            for (int o = 0; o < oc; o++)
                for (int dy = 0; dy < d; dy++)
                    for (int dx = 0; dx < d; dx++)
                        for (int y = 0; y < h; y++)
                            for (int ry = 0; ry < rh; ry++)
                                for (int x = 0; x < w; x++)
                                    for (int rx = 0; rx < rw; rx++) {
                                        size_t idx = (size_t)ti;
                                        idx = ((idx * h + (size_t)y) * w + (size_t)x) * st + (size_t)s;
                                        idx = (idx * rh + (size_t)ry) * d + (size_t)dy;
                                        idx = (idx * rw + (size_t)rx) * d + (size_t)dx;
                                        const size_t si = idx * oc + (size_t)o;
                                        const size_t di =
                                            ((((size_t)ti * st + s) * tgt_c + o * d * d + dy * d + dx) * OH + y * rh + ry) * OW + x * rw + rx;
                                        dst[di] = src[si];
                                    }
}

/* ---- primitives ------------------------------------------------------------------- */

static void linear(const float *x, int n, int in, const float *w, const float *b, int out, float *y) {
    for (int r = 0; r < n; r++) {
        const float *xr = x + (size_t)r * in;
        float *yr = y + (size_t)r * out;
        for (int o = 0; o < out; o++) {
            const float *wo = w + (size_t)o * in;
            double acc = b ? (double)b[o] : 0.0;
            for (int i = 0; i < in; i++) acc += (double)wo[i] * (double)xr[i];
            yr[o] = (float)acc;
        }
    }
}

/* NCHW conv, square kernel, stride 1, 'same' padding for odd k, no padding for k=1. */
static void conv2d(const float *x, int n, int cin, int H, int W,
                   const float *w, const float *b, int cout, int k, float *y) {
    const int pad = k / 2;
    for (int bi = 0; bi < n; bi++) {
        const float *xb = x + (size_t)bi * cin * H * W;
        float *yb = y + (size_t)bi * cout * H * W;
        for (int o = 0; o < cout; o++) {
            const float *wo = w + (size_t)o * cin * k * k;
            float *yo = yb + (size_t)o * H * W;
            for (int oy = 0; oy < H; oy++)
                for (int ox = 0; ox < W; ox++) {
                    double acc = b ? (double)b[o] : 0.0;
                    for (int c = 0; c < cin; c++)
                        for (int ky = 0; ky < k; ky++) {
                            const int iy = oy + ky - pad;
                            if (iy < 0 || iy >= H) continue;
                            for (int kx = 0; kx < k; kx++) {
                                const int ix = ox + kx - pad;
                                if (ix < 0 || ix >= W) continue;
                                acc += (double)wo[((size_t)c * k + ky) * k + kx] *
                                       (double)xb[((size_t)c * H + iy) * W + ix];
                            }
                        }
                    yo[(size_t)oy * W + ox] = (float)acc;
                }
        }
    }
}

static void silu_inplace(float *a, size_t n) {
    for (size_t i = 0; i < n; i++) a[i] = a[i] / (1.0f + expf(-a[i]));
}

/* ---- weights --------------------------------------------------------------------- */

static const float *need(dwd_wget get, void *ctx, const char *name, int64_t want) {
    int64_t got = 0;
    const float *p = get(ctx, name, &got);
    if (!p) { fprintf(stderr, "FAIL: dwd weight missing: %s\n", name); return NULL; }
    if (want >= 0 && got != want) {
        fprintf(stderr, "FAIL: dwd weight %s has %lld elems, want %lld\n", name,
                (long long)got, (long long)want);
        return NULL;
    }
    return p;
}

int dwd_init(h3vk2_dwd **out, const dwd_cfg *cfg, dwd_wget get, void *ctx) {
    *out = NULL;
    h3vk2_dwd *d = (h3vk2_dwd *)calloc(1, sizeof *d);
    if (!d) return -1;
    d->cfg = *cfg;
    d->proj = cfg->proj_channels > 0 ? cfg->proj_channels : 128;
    d->ch = cfg->channels > 0 ? cfg->channels : 32;
    d->nres = cfg->num_res_blocks > 0 ? cfg->num_res_blocks : 2;
    d->rpatch = cfg->refiner_patch > 0 ? cfg->refiner_patch : 2;
    if (d->nres > DWD_MAX_RES) { fprintf(stderr, "FAIL: dwd num_res_blocks %d > %d\n", d->nres, DWD_MAX_RES); free(d); return -1; }

    const int *p = cfg->patch;
    const int pc = cfg->pixel_channels;
    const int has_first = cfg->first_patch[0] > 0;
    if (has_first && (cfg->first_patch[1] != cfg->patch[1] || cfg->first_patch[2] != cfg->patch[2])) {
        /* the reference asserts this too: only the temporal extent of the first-frame patch may differ,
         * because every frame shares one packed-pixel spatial size. */
        fprintf(stderr, "FAIL: dwd first_patch %dx%d must match patch %dx%d spatially\n",
                cfg->first_patch[1], cfg->first_patch[2], cfg->patch[1], cfg->patch[2]);
        free(d);
        return -1;
    }
    d->feature_scale = sqrtf((float)cfg->inner_dim / (float)d->proj);

    if (cfg->has_refiner) {
        if (p[1] % d->rpatch || p[2] % d->rpatch) {
            fprintf(stderr, "FAIL: dwd patch %dx%d not divisible by refiner patch %d\n",
                    p[1], p[2], d->rpatch);
            free(d); return -1;
        }
        d->exp_shape[0] = p[0];
        d->exp_shape[1] = p[1] / d->rpatch;
        d->exp_shape[2] = p[2] / d->rpatch;
        d->exp_first[0] = cfg->first_patch[0];
        d->exp_first[1] = cfg->first_patch[1] / d->rpatch;
        d->exp_first[2] = cfg->first_patch[2] / d->rpatch;
    }

    if (cfg->linear_head) {
        d->lin_out = pc * prod3(p);
        d->w_lin = need(get, ctx, "dwd_linear_head.weight", (int64_t)d->lin_out * cfg->inner_dim);
        d->b_lin = need(get, ctx, "dwd_linear_head.bias", d->lin_out);
        if (!d->w_lin || !d->b_lin) { dwd_free(d); return -1; }
        if (has_first) {
            d->lin_first_out = pc * prod3(cfg->first_patch);
            d->w_lin_first = need(get, ctx, "first_frame_dwd_linear_head.weight",
                                  (int64_t)d->lin_first_out * cfg->inner_dim);
            d->b_lin_first = need(get, ctx, "first_frame_dwd_linear_head.bias", d->lin_first_out);
            if (!d->w_lin_first || !d->b_lin_first) { dwd_free(d); return -1; }
        }
    } else if (!cfg->has_refiner) {
        fprintf(stderr, "FAIL: dwd needs linear_head or has_refiner\n");
        free(d); return -1;
    }

    if (cfg->has_refiner) {
        d->w_fdown = need(get, ctx, "dwd_pixel_refiner.feature_down.weight",
                          (int64_t)d->proj * cfg->inner_dim);
        if (!d->w_fdown) { dwd_free(d); return -1; }
        const int64_t exp_n = (int64_t)d->ch * prod3(d->exp_shape) * d->proj;
        d->w_fexp = need(get, ctx, "dwd_pixel_refiner.feature_expand.weight", exp_n);
        if (!d->w_fexp) { dwd_free(d); return -1; }
        if (has_first) {
            const int64_t exp_f = (int64_t)d->ch * prod3(d->exp_first) * d->proj;
            d->w_fexp_first = need(get, ctx, "dwd_pixel_refiner.first_frame_feature_expand.weight", exp_f);
            if (!d->w_fexp_first) { dwd_free(d); return -1; }
        }
        const int packed = pc * d->rpatch * d->rpatch;
        if (cfg->linear_head) {
            d->w_pemb = need(get, ctx, "dwd_pixel_refiner.pixel_embed.weight", (int64_t)d->ch * packed);
            d->b_pemb = need(get, ctx, "dwd_pixel_refiner.pixel_embed.bias", d->ch);
            if (!d->w_pemb || !d->b_pemb) { dwd_free(d); return -1; }
        }
        for (int i = 0; i < d->nres; i++) {
            char nm[128];
            snprintf(nm, sizeof nm, "dwd_pixel_refiner.res_blocks.%d.conv1.weight", i);
            d->res[i].w1 = need(get, ctx, nm, (int64_t)d->ch * d->ch * 9);
            snprintf(nm, sizeof nm, "dwd_pixel_refiner.res_blocks.%d.conv1.bias", i);
            d->res[i].b1 = need(get, ctx, nm, d->ch);
            snprintf(nm, sizeof nm, "dwd_pixel_refiner.res_blocks.%d.conv2.weight", i);
            d->res[i].w2 = need(get, ctx, nm, (int64_t)d->ch * d->ch * 9);
            snprintf(nm, sizeof nm, "dwd_pixel_refiner.res_blocks.%d.conv2.bias", i);
            d->res[i].b2 = need(get, ctx, nm, d->ch);
            d->res[i].ch = d->ch;
            if (!d->res[i].w1 || !d->res[i].b1 || !d->res[i].w2 || !d->res[i].b2) { dwd_free(d); return -1; }
        }
        if (cfg->linear_head) {
            d->w_out = need(get, ctx, "dwd_pixel_refiner.out.weight", (int64_t)packed * d->ch * 9);
            d->b_out = need(get, ctx, "dwd_pixel_refiner.out.bias", packed);
            if (!d->w_out || !d->b_out) { dwd_free(d); return -1; }
        }
    }
    *out = d;
    return 0;
}

void dwd_free(h3vk2_dwd *d) { free(d); }   /* weights are borrowed; nothing to release */

int dwd_num_frames(const h3vk2_dwd *d, int t) {
    const int st = d->cfg.patch[0];
    const int ft = d->cfg.first_patch[0] > 0 ? d->cfg.first_patch[0] : st;
    int n = 0;
    for (int i = 0; i < t; i++) n += is_first_frame(i, d->cfg.first_period) ? ft : st;
    return n;
}

/* Expand (t, h*w, proj) token features into (frames, ch*prod(shape), H, W) for one patch geometry. */
static int expand_features(const h3vk2_dwd *d, const float *feat, int tframes, int h, int w,
                           const int shape[3], const float *w_exp, int first_only, float *out_map) {
    (void)first_only;
    const int per = shape[1] * shape[2];
    const int cout = d->ch * per;
    const int OH = h * shape[1], OW = w * shape[2];
    const int frames = tframes * shape[0];

    float *proj = xcalloc((size_t)tframes * h * w * d->ch * per);
    float *packed = xcalloc((size_t)tframes * h * w * cout);
    if (!proj || !packed) { free(proj); free(packed); return -1; }

    linear(feat, tframes * h * w, d->proj, w_exp, NULL, cout, proj);
    dwd_unpack_repatch(proj, tframes, h, w, cout, shape, 1, packed);

    /* packed is (frames, cout, OH, OW) already */
    memcpy(out_map, packed, (size_t)frames * cout * OH * OW * sizeof(float));
    free(proj); free(packed);
    return 0;
}

int dwd_forward(const h3vk2_dwd *d, const float *features, int t, int h, int w, float *pixels) {
    const dwd_cfg *c = &d->cfg;
    const int pc = c->pixel_channels;
    const int has_first = c->first_patch[0] > 0;
    const int frames = dwd_num_frames(d, t);
    const int packed_head = pc * prod3(c->patch);
    const int dst_patch = c->has_refiner ? d->rpatch : 1;
    const int packed_ref = pc * dst_patch * dst_patch;

    /* ---- 1. linear heads -> packed pixels per token geometry ---- */
    float *head_pix = NULL;   /* (frames, packed_ref, Hh, Wh) */
    int Hh = 0, Wh = 0;

    if (c->linear_head) {
        const int rh = c->patch[1] / dst_patch, rw = c->patch[2] / dst_patch;
        const int rh_f = has_first ? c->first_patch[1] / dst_patch : rh;
        const int rw_f = has_first ? c->first_patch[2] / dst_patch : rw;
        Hh = h * (has_first ? rh_f : rh);
        Wh = w * (has_first ? rw_f : rw);
        if (has_first) { Hh = h * rh_f; Wh = w * rw_f; }
        head_pix = xcalloc((size_t)frames * packed_ref * Hh * Wh);
        if (!head_pix) return -1;

        float *raw = xcalloc((size_t)t * h * w * packed_head);
        float *raw_f = has_first ? xcalloc((size_t)t * h * w * d->lin_first_out) : NULL;
        if (!raw || (has_first && !raw_f)) { free(raw); free(raw_f); free(head_pix); return -1; }

        /* first / rest split, exactly as _first_frame_layout */
        int nfirst = 0;
        int *idx_first = (int *)malloc(sizeof(int) * (size_t)t);
        int *idx_rest = (int *)malloc(sizeof(int) * (size_t)t);
        int *order = (int *)malloc(sizeof(int) * (size_t)(t * (has_first ? c->first_patch[0] : c->patch[0])));
        if (!idx_first || !idx_rest || !order) { free(idx_first); free(idx_rest); free(order); free(raw); free(raw_f); free(head_pix); return -1; }
        for (int i = 0; i < t; i++) if (is_first_frame(i, c->first_period)) idx_first[nfirst++] = i;
        int nrest = 0;
        for (int i = 0; i < t; i++) { int f = 0; for (int k = 0; k < nfirst; k++) if (idx_first[k] == i) f = 1; if (!f) idx_rest[nrest++] = i; }

        if (has_first && nfirst) {
            float *ff = xcalloc((size_t)nfirst * h * w * c->inner_dim);
            if (!ff) { free(idx_first); free(idx_rest); free(order); free(raw); free(raw_f); free(head_pix); return -1; }
            for (int k = 0; k < nfirst; k++)
                memcpy(ff + (size_t)k * h * w * c->inner_dim,
                       features + (size_t)idx_first[k] * h * w * c->inner_dim,
                       sizeof(float) * h * w * c->inner_dim);
            linear(ff, nfirst * h * w, c->inner_dim, d->w_lin_first, d->b_lin_first, d->lin_first_out, raw_f);
            free(ff);
        }
        /* rest (and everything when there is no first-frame head) through the main head */
        if (nrest || !has_first) {
            const int ntot = has_first ? nrest : t;
            float *rf = xcalloc((size_t)ntot * h * w * c->inner_dim);
            if (!rf) { free(idx_first); free(idx_rest); free(order); free(raw); free(raw_f); free(head_pix); return -1; }
            for (int k = 0; k < ntot; k++) {
                const int ti = has_first ? idx_rest[k] : k;
                memcpy(rf + (size_t)k * h * w * c->inner_dim,
                       features + (size_t)ti * h * w * c->inner_dim,
                       sizeof(float) * h * w * c->inner_dim);
            }
            float *dst = raw;
            float *tmp = xcalloc((size_t)ntot * h * w * packed_head);
            if (!tmp) { free(rf); free(idx_first); free(idx_rest); free(order); free(raw); free(raw_f); free(head_pix); return -1; }
            linear(rf, ntot * h * w, c->inner_dim, d->w_lin, d->b_lin, packed_head, tmp);
            /* repack to dst_patch and append after the first-frame block */
            float *rp = xcalloc((size_t)ntot * c->patch[0] * packed_ref * (h * c->patch[1] / dst_patch) * (w * c->patch[2] / dst_patch));
            if (!rp) { free(tmp); free(rf); free(idx_first); free(idx_rest); free(order); free(raw); free(raw_f); free(head_pix); return -1; }
            dwd_unpack_repatch(tmp, ntot, h, w, packed_head, c->patch, dst_patch, rp);
            const int Hr = h * (c->patch[1] / dst_patch), Wr = w * (c->patch[2] / dst_patch);
            const int fr = ntot * c->patch[0];
            memcpy(dst, rp, (size_t)fr * packed_ref * Hr * Wr * sizeof(float));
            dwd_dump("c_lin_rep", dst, (size_t)fr * packed_ref * Hr * Wr);
            free(rp); free(tmp); free(rf);
        }
        /* no first-frame head: raw already holds the whole clip in frame order */
        if (!has_first)
            memcpy(head_pix, raw, (size_t)frames * packed_ref * Hh * Wh * sizeof(float));

        /* interleave first/rest into one frame sequence (order from _first_frame_layout) */
        if (has_first && nfirst) {
            const int ft = c->first_patch[0], st = c->patch[0];
            for (int i = 0, oi = 0; i < t; i++) {
                if (is_first_frame(i, c->first_period)) {
                    int fi = -1; for (int k = 0; k < nfirst; k++) if (idx_first[k] == i) fi = k;
                    if (fi < 0) { free(idx_first); free(idx_rest); free(order); free(raw); free(raw_f); free(head_pix); return -1; }
                    for (int s = 0; s < ft; s++, oi++)
                        memcpy(head_pix + (size_t)oi * packed_ref * Hh * Wh,
                               raw_f + (size_t)(fi * ft + s) * packed_ref * Hh * Wh,
                               sizeof(float) * packed_ref * Hh * Wh);
                } else {
                    int ri = -1; for (int k = 0; k < nrest; k++) if (idx_rest[k] == i) ri = k;
                    if (ri < 0) { free(idx_first); free(idx_rest); free(order); free(raw); free(raw_f); free(head_pix); return -1; }
                    for (int s = 0; s < st; s++, oi++)
                        memcpy(head_pix + (size_t)oi * packed_ref * Hh * Wh,
                               raw + (size_t)(nfirst * ft + ri * st + s) * packed_ref * Hh * Wh,
                               sizeof(float) * packed_ref * Hh * Wh);
                }
            }
        }
        free(idx_first); free(idx_rest); free(order); free(raw); free(raw_f);
    }

    /* ---- 2. refiner (ConvRefiner.refine with the full clip window) ---- */
    float *final_pix = head_pix;
    int Fh = Hh, Fw = Wh;

    if (c->has_refiner) {
        const int conv_in = c->linear_head ? packed_ref : d->ch * prod3(d->exp_shape);
        const int Hm = h * d->exp_shape[1], Wm = w * d->exp_shape[2];
        const int OHm = Hm, OWm = Wm;
        const int n = frames;

        /* feature_down * feature_scale -> (n, proj) tokens */
        float *proj = xcalloc((size_t)t * h * w * d->proj);
        float *fmap = xcalloc((size_t)n * d->ch * prod3(d->exp_shape) * OHm * OWm);
        float *xbuf = xcalloc((size_t)n * conv_in * Hm * Wm);
        float *tmp = xcalloc((size_t)n * d->ch * Hm * Wm);
        if (!proj || !fmap || !xbuf || !tmp) {
            free(proj); free(fmap); free(xbuf); free(tmp); free(head_pix); return -1;
        }
        linear(features, t * h * w, c->inner_dim, d->w_fdown, NULL, d->proj, proj);
        for (size_t i = 0; i < (size_t)t * h * w * d->proj; i++) proj[i] *= d->feature_scale;

        if (expand_features(d, proj, t, h, w, d->exp_shape, d->w_fexp, 0, fmap) != 0) {
            free(proj); free(fmap); free(xbuf); free(tmp); free(head_pix); return -1;
        }
        /* frames beyond the token grid (t*shape[0]) repeat nothing: the token grid already covers them */
        dwd_dump("c_fmap", fmap, (size_t)n * d->ch * prod3(d->exp_shape) * OHm * OWm);
        if (c->linear_head) {
            memcpy(xbuf, head_pix, (size_t)n * packed_ref * Hm * Wm * sizeof(float));
            conv2d(xbuf, n, packed_ref, Hm, Wm, d->w_pemb, d->b_pemb, d->ch, 1, tmp);
            for (size_t i = 0; i < (size_t)n * d->ch * Hm * Wm; i++) xbuf[i] = tmp[i] + fmap[i];
        } else {
            memcpy(xbuf, fmap, (size_t)n * conv_in * Hm * Wm * sizeof(float));
        }
        silu_inplace(xbuf, (size_t)n * d->ch * Hm * Wm);

        float *a = xcalloc((size_t)n * d->ch * Hm * Wm);
        if (!a) { free(proj); free(fmap); free(xbuf); free(tmp); free(head_pix); return -1; }
        for (int r = 0; r < d->nres; r++) {
            conv2d(xbuf, n, d->ch, Hm, Wm, d->res[r].w1, d->res[r].b1, d->ch, 3, a);
            silu_inplace(a, (size_t)n * d->ch * Hm * Wm);
            conv2d(a, n, d->ch, Hm, Wm, d->res[r].w2, d->res[r].b2, d->ch, 3, tmp);
            for (size_t i = 0; i < (size_t)n * d->ch * Hm * Wm; i++) xbuf[i] = tmp[i] + xbuf[i];
        }
        float *outc = xcalloc((size_t)n * packed_ref * Hm * Wm);
        if (!outc) { free(a); free(proj); free(fmap); free(xbuf); free(tmp); free(head_pix); return -1; }
        conv2d(xbuf, n, d->ch, Hm, Wm, d->w_out, d->b_out, packed_ref, 3, outc);
        if (c->linear_head)
            for (size_t i = 0; i < (size_t)n * packed_ref * Hm * Wm; i++) outc[i] += head_pix[i];

        dwd_dump("c_outc", outc, (size_t)n * packed_ref * Hm * Wm);
        /* pixel shuffle into (frames, pc, H, W) */
        const int r = d->rpatch;
        const int CH = Hm * r, CW = Wm * r;
        final_pix = xcalloc((size_t)n * pc * CH * CW);
        if (!final_pix) { free(outc); free(a); free(proj); free(fmap); free(xbuf); free(tmp); free(head_pix); return -1; }
        dwd_pixel_shuffle(outc, n, pc, Hm, Wm, r, final_pix);
        Fh = CH; Fw = CW;

        free(outc); free(a); free(proj); free(fmap); free(xbuf); free(tmp);
    }

    /* ---- 3. (frames, pc, H, W) -> (pc, frames, H, W) ---- */
    for (int f = 0; f < frames; f++)
        for (int ch = 0; ch < pc; ch++)
            for (int y = 0; y < Fh; y++)
                memcpy(pixels + (((size_t)ch * frames + f) * Fh + y) * Fw,
                       final_pix + (((size_t)f * pc + ch) * Fh + y) * Fw,
                       sizeof(float) * Fw);

    if (final_pix != head_pix) free(final_pix);
    free(head_pix);
    return 0;
}

void dwd_color_decode(const h3vk2_dwd *d, const float *x, float *out, size_t n) {
    /* v = x * std + mean, then (v + 1) * 0.5. Channels-major, so stride n/3 per channel. */
    const size_t per = n / 3;
    for (int c = 0; c < 3; c++) {
        const float s = d->cfg.color_std[c], m = d->cfg.color_mean[c];
        for (size_t i = 0; i < per; i++) {
            const size_t k = (size_t)c * per + i;
            out[k] = (x[k] * s + m + 1.0f) * 0.5f;
        }
    }
}
