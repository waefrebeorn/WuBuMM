/* tae_decode.c — C11 TAE-H3 decoder. See tae_decode.h and docs/H3_TAE_DECODER.md.
 *
 * The module sequence is built from the checkpoint's own indices, exactly as the reference
 * (h3_tae.py, following ComfyUI's TAESD blocks) does it:
 *
 *   - an index with "<i>.conv.0.weight" is a Block
 *   - an index with "<i>.weight" (3x3) is a plain conv
 *   - a MISSING index is Clamp at 0, ReLU at 2, and Upsample(2) everywhere else
 *
 * Building from the file rather than a hard-coded list is deliberate: it is what catches a
 * wrong checkpoint. The local 22.7 MB variant wants 512 input channels where its predecessor
 * emits 256, and tae_open refuses it instead of producing garbage.
 *
 * Block: ReLU( conv3x3 -> ReLU -> conv3x3 -> ReLU -> conv3x3  +  skip(x) )
 *        skip is identity when channels match, else a 1x1 conv (no bias).
 * Clamp: tanh(x / 3) * 3
 *
 * The skip is computed BEFORE the three convs run: they ping-pong through two buffers and
 * would otherwise destroy the block input before it could be added back.
 */
#include "tae_decode.h"
#include "wubumm_st.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TAE_MAX_CH 128   /* the H3 TAE peaks at 96; headroom for variants */

typedef enum { M_CLAMP, M_RELU, M_UPSAMPLE, M_CONV, M_BLOCK } mod_kind;

typedef struct {
    float *w;      /* [co][ci][k][k] as stored in the file */
    float *wp;     /* packed [ci][ky][kx][co] - inner loop over co becomes contiguous */
    float *b;      /* [co] or NULL */
    int ci, co, k;
} conv_t;

typedef struct {
    conv_t c[3];
    float *skip_w; /* [co][ci][1][1] or NULL for identity */
    int ci, co;
} block_t;

typedef struct {
    mod_kind kind;
    conv_t conv;    /* M_CONV */
    block_t block;  /* M_BLOCK */
    int idx;
} module_t;

struct tae {
    module_t *mods;
    int n_mods;
    int ch_in, ch_out, ratio;
    wst_ctx_t *st;
    void **owned;   /* every allocation, so close is one loop and cannot leak */
    int n_owned;
};

/* ---------- allocation + loading ---------- */

static void *own(tae_t *t, size_t bytes) {
    void *p = calloc(1, bytes);
    if (!p) { fprintf(stderr, "TAE: out of memory (%zu bytes)\n", bytes); return NULL; }
    void **g = realloc(t->owned, (size_t)(t->n_owned + 1) * sizeof(void *));
    if (!g) { free(p); return NULL; }
    t->owned = g;
    t->owned[t->n_owned++] = p;
    return p;
}

static float *load_tensor(tae_t *t, const char *key, uint64_t expect) {
    const wst_tensor_t *tensor = wst_find_tensor(t->st, key);
    if (!tensor) { fprintf(stderr, "TAE: missing tensor '%s'\n", key); return NULL; }
    if (expect && tensor->n_elements != expect) {
        fprintf(stderr, "TAE: '%s' has %llu elements, expected %llu\n", key,
                (unsigned long long)tensor->n_elements, (unsigned long long)expect);
        return NULL;
    }
    float *dst = own(t, (size_t)tensor->n_elements * sizeof(float));
    if (!dst) return NULL;
    if (!wst_read_tensor_f32(t->st, tensor, dst)) {
        fprintf(stderr, "TAE: cannot read '%s'\n", key);
        return NULL;
    }
    return dst;
}

static int tensor_dims(tae_t *t, const char *key, int *out, int want) {
    const wst_tensor_t *wt = wst_find_tensor(t->st, key);
    if (!wt || wt->n_dims != want) return -1;
    for (int i = 0; i < want; i++) out[i] = (int)wt->shape[i];
    return 0;
}

/* Pack [co][ci][ky][kx] -> [ci][ky][kx][co].
 *
 * The conv's inner loop runs over output channels for a fixed input tap. With the file's
 * layout that read has stride ci*k*k, which cannot vectorise and misses cache on every tap.
 * Packed, the 96 weights of one tap are one contiguous row that stays in L1 and the compiler
 * vectorises the accumulate.
 *
 * The accumulation ORDER per output channel is unchanged - still (ci, ky, kx) in sequence -
 * so this is bit-identical to the direct implementation, not merely close. */
static int pack_weights(tae_t *t, conv_t *c) {
    const size_t taps = (size_t)c->ci * (size_t)c->k * (size_t)c->k;
    c->wp = own(t, taps * (size_t)c->co * sizeof(float));
    if (!c->wp) return -1;
    for (int i = 0; i < c->ci; i++)
        for (int ky = 0; ky < c->k; ky++)
            for (int kx = 0; kx < c->k; kx++) {
                const size_t tap = ((size_t)i * (size_t)c->k + (size_t)ky) * (size_t)c->k + (size_t)kx;
                float *dst = c->wp + tap * (size_t)c->co;
                for (int o = 0; o < c->co; o++)
                    dst[o] = c->w[((size_t)o * (size_t)c->ci * (size_t)c->k +
                                   (size_t)i * (size_t)c->k + (size_t)ky) * (size_t)c->k +
                                  (size_t)kx];
            }
    return 0;
}

/* sub >= 0 loads "<idx>.conv.<sub>.{weight,bias}"; sub < 0 loads "<idx>.{weight,bias}". */
static int load_conv(tae_t *t, int idx, int sub, conv_t *c) {
    char key[64], bkey[64];
    if (sub >= 0) {
        snprintf(key, sizeof key, "%d.conv.%d.weight", idx, sub);
        snprintf(bkey, sizeof bkey, "%d.conv.%d.bias", idx, sub);
    } else {
        snprintf(key, sizeof key, "%d.weight", idx);
        snprintf(bkey, sizeof bkey, "%d.bias", idx);
    }
    int d[4];
    if (tensor_dims(t, key, d, 4) != 0 || d[2] != d[3]) {
        fprintf(stderr, "TAE: '%s' is not a square 4-D conv weight\n", key);
        return -1;
    }
    c->co = d[0]; c->ci = d[1]; c->k = d[2];
    c->w = load_tensor(t, key, 0);
    if (!c->w) return -1;

    if (wst_find_tensor(t->st, bkey)) {
        c->b = load_tensor(t, bkey, (uint64_t)c->co);
        if (!c->b) return -1;
    } else {
        c->b = NULL;   /* the plain convs at 7/12/17/21 genuinely have no bias */
    }
    return pack_weights(t, c);
}

/* ---------- primitives ---------- */

static double now_sec(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* NCHW conv with zero padding, padded ONCE so the hot loop is branch-free.
 *
 * The inner statement `d[x] += wv * s[x]` runs over contiguous x, which is what makes the
 * compiler emit packed AVX2 FMAs. The previous version walked pixel -> taps -> channels with
 * a 96-float stack accumulator, costing two memory operations per FMA and vectorising
 * nothing; the profile showed module 22 alone at 1163 ms.
 *
 * Accumulation order per output element is unchanged: bias first, then taps in (i, ky, kx)
 * order. Same sequence of float adds, so results are bit-identical to the direct version. */
static void conv_apply(const conv_t *c, const float *in, float *out, int h, int w, float *pad) {
    const int ci = c->ci, co = c->co, k = c->k, r = k / 2;
    const int ph = h + 2 * r, pw = w + 2 * r;
    const size_t pplane = (size_t)ph * (size_t)pw;
    const size_t plane = (size_t)h * (size_t)w;

    if (co > TAE_MAX_CH) { fprintf(stderr, "TAE: co %d exceeds TAE_MAX_CH\n", co); return; }

    for (int i = 0; i < ci; i++) {
        float *dst = pad + (size_t)i * pplane;
        memset(dst, 0, pplane * sizeof(float));
        const float *src = in + (size_t)i * plane;
        for (int y = 0; y < h; y++)
            memcpy(dst + (size_t)(y + r) * (size_t)pw + (size_t)r,
                   src + (size_t)y * (size_t)w, (size_t)w * sizeof(float));
    }

    /* One output channel at a time, vectorising over x. OC-blocking (4 channels sharing an
     * input load) was implemented and measured SLOWER here - 40.4 s vs 35.9 s for the same
     * 512x512 frame, and 42.9 s when the nb tests sat inside the x loop. This conv is bound by
     * dst read-modify-write traffic, not by input reads, so cutting input traffic buys nothing
     * and the extra accumulator streams cost. Do not re-add it without new evidence. */
    for (int o = 0; o < co; o++) {
        float *dst = out + (size_t)o * plane;
        const float bias = c->b ? c->b[o] : 0.0f;
        for (size_t p = 0; p < plane; p++) dst[p] = bias;

        for (int i = 0; i < ci; i++) {
            const float *src = pad + (size_t)i * pplane;
            for (int ky = 0; ky < k; ky++) {
                for (int kx = 0; kx < k; kx++) {
                    const size_t tap = ((size_t)i * (size_t)k + (size_t)ky) * (size_t)k + (size_t)kx;
                    const float wv = c->wp[tap * (size_t)co + (size_t)o];
                    for (int y = 0; y < h; y++) {
                        /* padded coords: input row y+ky, column x+kx (the +r cancels the -r) */
                        const float *s = src + (size_t)(y + ky) * (size_t)pw + (size_t)kx;
                        float *d = dst + (size_t)y * (size_t)w;
                        for (int x = 0; x < w; x++) d[x] += wv * s[x];
                    }
                }
            }
        }
    }
}

/* padded scratch elements a conv of this shape needs */
static size_t conv_pad_elems(const conv_t *c, int h, int w) {
    const int r = c->k / 2;
    return (size_t)c->ci * (size_t)(h + 2 * r) * (size_t)(w + 2 * r);
}

/* 1x1 conv used as a channel-mixing skip: out[o] = sum_i w[o][i] * in[i] */
static void conv1x1_apply(const float *w, const float *in, float *out,
                          int ci, int co, size_t plane) {
    for (int o = 0; o < co; o++) {
        float *dst = out + (size_t)o * plane;
        for (size_t p = 0; p < plane; p++) dst[p] = 0.0f;
        for (int i = 0; i < ci; i++) {
            const float k = w[(size_t)o * (size_t)ci + (size_t)i];
            const float *src = in + (size_t)i * plane;
            for (size_t p = 0; p < plane; p++) dst[p] += k * src[p];
        }
    }
}

static void relu_inplace(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) if (x[i] < 0.0f) x[i] = 0.0f;
}

static void clamp_apply(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = tanhf(x[i] / 3.0f) * 3.0f;
}

static void upsample2_nearest(const float *in, float *out, int c, int h, int w) {
    const int h2 = h * 2, w2 = w * 2;
    for (int ch = 0; ch < c; ch++) {
        const float *src = in + (size_t)ch * (size_t)h * (size_t)w;
        float *dst = out + (size_t)ch * (size_t)h2 * (size_t)w2;
        for (int y = 0; y < h2; y++) {
            const float *row = src + (size_t)(y >> 1) * (size_t)w;
            float *drow = dst + (size_t)y * (size_t)w2;
            for (int x = 0; x < w2; x++) drow[x] = row[x >> 1];
        }
    }
}

/* ---------- construction ---------- */

/* Largest tensor any stage can need, so the ping-pong buffers are allocated once per frame. */
static size_t max_elems(const tae_t *t, int h, int w) {
    size_t best = (size_t)h * (size_t)w * (size_t)t->ch_in;
    int scale = 1, ch = t->ch_in;
    for (int i = 0; i < t->n_mods; i++) {
        const module_t *m = &t->mods[i];
        if (m->kind == M_UPSAMPLE) scale *= 2;
        else if (m->kind == M_CONV) ch = m->conv.co;
        else if (m->kind == M_BLOCK) ch = m->block.co;
        size_t n = (size_t)ch * (size_t)(h * scale) * (size_t)(w * scale);
        if (n > best) best = n;
    }
    return best;
}

/* Largest padded scratch any conv in the chain needs. */
static size_t pad_capacity(const tae_t *t, int h, int w) {
    size_t best = 1;
    int scale = 1;
    for (int i = 0; i < t->n_mods; i++) {
        const module_t *m = &t->mods[i];
        if (m->kind == M_UPSAMPLE) { scale *= 2; continue; }
        if (m->kind == M_CONV) {
            size_t n = conv_pad_elems(&m->conv, h * scale, w * scale);
            if (n > best) best = n;
        } else if (m->kind == M_BLOCK) {
            size_t n = conv_pad_elems(&m->block.c[0], h * scale, w * scale);
            if (n > best) best = n;
        }
    }
    return best;
}

tae_t *tae_open(const char *path) {
    wst_ctx_t *st = wst_open(path);
    if (!st) { fprintf(stderr, "TAE: cannot open %s\n", path); return NULL; }

    tae_t *t = calloc(1, sizeof *t);
    if (!t) { wst_close(st); return NULL; }
    t->st = st;

    /* Highest "<i>.*" index, tolerating both "i.*" and "decoder.i.*" layouts. */
    int64_t n = wst_n_tensors(st);
    int top = -1;
    for (int64_t i = 0; i < n; i++) {
        const wst_tensor_t *tensor = wst_tensor_by_index(st, i);
        const char *name = tensor ? tensor->name : NULL;
        if (!name) continue;
        if (!strncmp(name, "decoder.", 8)) name += 8;
        char *end = NULL;
        long v = strtol(name, &end, 10);
        if (end && *end == '.' && v >= 0 && v < 1000 && (int)v > top) top = (int)v;
    }
    if (top < 0) { fprintf(stderr, "TAE: no indexed modules in %s\n", path); goto fail; }

    t->mods = calloc((size_t)top + 1, sizeof(module_t));
    if (!t->mods) goto fail;

    int ch = -1;
    for (int i = 0; i <= top; i++) {
        char probe[64], probe2[64];
        snprintf(probe, sizeof probe, "%d.conv.0.weight", i);
        snprintf(probe2, sizeof probe2, "%d.weight", i);
        int is_block = wst_find_tensor(st, probe) != NULL;
        int is_conv = !is_block && wst_find_tensor(st, probe2) != NULL;

        module_t *m = &t->mods[t->n_mods];
        m->idx = i;

        if (!is_block && !is_conv) {
            if (i == 0)      m->kind = M_CLAMP;
            else if (i == 2) m->kind = M_RELU;
            else             m->kind = M_UPSAMPLE;
            t->n_mods++;
            continue;
        }

        if (is_conv) {
            m->kind = M_CONV;
            if (load_conv(t, i, -1, &m->conv) != 0) goto fail;
            if (ch >= 0 && m->conv.ci != ch) {
                fprintf(stderr, "TAE: module %d wants %d input channels, chain has %d\n",
                        i, m->conv.ci, ch);
                goto fail;
            }
            ch = m->conv.co;
            t->n_mods++;
            continue;
        }

        m->kind = M_BLOCK;
        for (int s = 0; s < 3; s++)
            if (load_conv(t, i, s * 2, &m->block.c[s]) != 0) goto fail;
        /* chain: c0 out -> c1 in, c1 out -> c2 in ; block in = c0.ci, block out = c2.co */
        if (m->block.c[0].co != m->block.c[1].ci ||
            m->block.c[1].co != m->block.c[2].ci) {
            fprintf(stderr, "TAE: module %d block convs do not chain "
                            "(%d->%d, %d->%d, %d->%d)\n", i,
                    m->block.c[0].ci, m->block.c[0].co,
                    m->block.c[1].ci, m->block.c[1].co,
                    m->block.c[2].ci, m->block.c[2].co);
            goto fail;
        }
        m->block.ci = m->block.c[0].ci;
        m->block.co = m->block.c[2].co;
        if (ch >= 0 && m->block.ci != ch) {
            fprintf(stderr, "TAE: module %d block wants %d input channels, chain has %d\n",
                    i, m->block.ci, ch);
            goto fail;
        }
        if (m->block.ci != m->block.co) {
            char sk[64];
            snprintf(sk, sizeof sk, "%d.skip.weight", i);
            m->block.skip_w = load_tensor(t, sk,
                                          (uint64_t)m->block.co * (uint64_t)m->block.ci);
            if (!m->block.skip_w) goto fail;
        }
        ch = m->block.co;
        t->n_mods++;
    }

    if (ch <= 0) goto fail;
    t->ch_out = ch;

    t->ch_in = -1;
    for (int i = 0; i < t->n_mods; i++)
        if (t->mods[i].kind == M_CONV) { t->ch_in = t->mods[i].conv.ci; break; }
    if (t->ch_in <= 0) goto fail;

    t->ratio = 1;
    for (int i = 0; i < t->n_mods; i++) if (t->mods[i].kind == M_UPSAMPLE) t->ratio *= 2;

    return t;

fail:
    tae_close(t);
    return NULL;
}

/* ---------- decode ---------- */

int tae_decode_frame(tae_t *t, const float *latents, int h, int w, float *out) {
    if (!t || !latents || !out || h <= 0 || w <= 0) return -1;

    /* Hoisted once: a getenv() inside the module loop would cost more than the profile. */
    const int prof = getenv("TAE_PROFILE") != NULL;
    /* Per-module checksums for cross-checking a backend step by step; see TAE-TRACE in
     * tae_gpu.c. Costs a full pass over the activations per step, so it is off by default. */
    const int trace = getenv("TAE_TRACE") != NULL;

    const size_t cap = max_elems(t, h, w);
    const size_t padcap = pad_capacity(t, h, w);
    float *buf_a = malloc(cap * sizeof(float));
    float *buf_b = malloc(cap * sizeof(float));
    float *skip  = malloc(cap * sizeof(float));
    float *pad   = malloc(padcap * sizeof(float));
    if (!buf_a || !buf_b || !skip || !pad) {
        free(buf_a); free(buf_b); free(skip); free(pad); return -1;
    }

    int cur_ch = t->ch_in, cur_h = h, cur_w = w;
    float *cur = buf_a, *nxt = buf_b;
    memcpy(cur, latents, (size_t)cur_ch * (size_t)h * (size_t)w * sizeof(float));

    for (int i = 0; i < t->n_mods; i++) {
        const module_t *m = &t->mods[i];
        const size_t plane = (size_t)cur_h * (size_t)cur_w;
        const double t_start = prof ? now_sec() : 0.0;

        switch (m->kind) {
        case M_CLAMP:
            clamp_apply(cur, (size_t)cur_ch * plane);
            break;

        case M_RELU:
            relu_inplace(cur, (size_t)cur_ch * plane);
            break;

        case M_UPSAMPLE:
            upsample2_nearest(cur, nxt, cur_ch, cur_h, cur_w);
            cur_h *= 2; cur_w *= 2;
            { float *s = cur; cur = nxt; nxt = s; }
            break;

        case M_CONV:
            conv_apply(&m->conv, cur, nxt, cur_h, cur_w, pad);
            cur_ch = m->conv.co;
            { float *s = cur; cur = nxt; nxt = s; }
            break;

        case M_BLOCK: {
            const int co = m->block.co, ci = m->block.ci;
            /* skip first: the convs below overwrite the block input by swapping buffers */
            if (m->block.skip_w) conv1x1_apply(m->block.skip_w, cur, skip, ci, co, plane);
            else memcpy(skip, cur, (size_t)co * plane * sizeof(float));

            conv_apply(&m->block.c[0], cur, nxt, cur_h, cur_w, pad);
            relu_inplace(nxt, (size_t)co * plane);
            { float *s = cur; cur = nxt; nxt = s; }

            conv_apply(&m->block.c[1], cur, nxt, cur_h, cur_w, pad);
            relu_inplace(nxt, (size_t)co * plane);
            { float *s = cur; cur = nxt; nxt = s; }

            conv_apply(&m->block.c[2], cur, nxt, cur_h, cur_w, pad);
            { float *s = cur; cur = nxt; nxt = s; }

            for (size_t p = 0; p < (size_t)co * plane; p++) {
                const float v = cur[p] + skip[p];
                cur[p] = v < 0.0f ? 0.0f : v;   /* the block's fuse ReLU */
            }
            cur_ch = co;
            break;
        }
        }
        if (trace) {
            const size_t tn = (size_t)cur_ch * plane;
            double sum = 0.0, amax = 0.0;
            for (size_t p2 = 0; p2 < tn; p2++) {
                sum += cur[p2];
                if (fabs((double)cur[p2]) > amax) amax = fabs((double)cur[p2]);
            }
            fprintf(stderr, "TAE-TRACE %2d kind=%d %dx%d ch=%d n=%zu sum=%.6f absmax=%.6f\n",
                    i, (int)m->kind, cur_w, cur_h, cur_ch, tn, sum, amax);
        }
        if (prof) {
            fprintf(stderr, "TAE-PROF %2d kind=%d %4dx%-4d ch=%-3d %8.2f ms\n",
                    m->idx, (int)m->kind, cur_w, cur_h, cur_ch,
                    (now_sec() - t_start) * 1000.0);
        }
    }

    memcpy(out, cur, (size_t)t->ch_out * (size_t)cur_h * (size_t)cur_w * sizeof(float));

    free(buf_a);
    free(buf_b);
    free(skip);
    free(pad);
    return 0;
}

void tae_dump(const tae_t *t) {
    if (!t) return;
    int scale = 1;
    fprintf(stderr, "TAE: %d modules, %d -> %d channels, %dx upscale\n",
            t->n_mods, t->ch_in, t->ch_out, t->ratio);
    for (int i = 0; i < t->n_mods; i++) {
        const module_t *m = &t->mods[i];
        switch (m->kind) {
        case M_CLAMP:    fprintf(stderr, "  %2d Clamp tanh(x/3)*3\n", m->idx); break;
        case M_RELU:     fprintf(stderr, "  %2d ReLU\n", m->idx); break;
        case M_UPSAMPLE: scale *= 2; fprintf(stderr, "  %2d Upsample x2 -> %dx\n", m->idx, scale); break;
        case M_CONV:     fprintf(stderr, "  %2d Conv %d->%d %dx%d%s -> %dx\n", m->idx,
                                 m->conv.ci, m->conv.co, m->conv.k, m->conv.k,
                                 m->conv.b ? "+b" : "", scale); break;
        case M_BLOCK:    fprintf(stderr, "  %2d Block %d->%d (%s) -> %dx\n", m->idx,
                                 m->block.ci, m->block.co,
                                 m->block.skip_w ? "1x1 skip" : "identity skip", scale); break;
        }
    }
}

void tae_close(tae_t *t) {
    if (!t) return;
    if (t->owned) {
        for (int i = 0; i < t->n_owned; i++) free(t->owned[i]);
        free(t->owned);
    }
    free(t->mods);
    if (t->st) wst_close(t->st);
    free(t);
}

int tae_channels_in(const tae_t *t) { return t ? t->ch_in : 0; }
int tae_upsample_ratio(const tae_t *t) { return t ? t->ratio : 0; }

#ifdef TAE_TEST_HOOKS
/* Compare conv_apply against a deliberately naive, independently written reference.
 *
 * conv_apply is optimised for reuse (pixel -> taps -> channels); the reference below is the
 * obvious output-major triple loop. If the two disagree the fast one has an indexing bug, and
 * that is exactly the class of bug that "it compiles and runs" does not catch.
 * Returns 0 on agreement. */
int tae_selftest_conv(void) {
    enum { CI = 5, CO = 7, K = 3, H = 6, W = 5 };
    conv_t c; c.ci = CI; c.co = CO; c.k = K;
    float w[CI * CO * K * K], wp[CI * CO * K * K], b[CO];
    unsigned s = 12345u;
    for (int i = 0; i < CI * CO * K * K; i++) {
        s = s * 1664525u + 1013904223u;
        w[i] = ((float)(s >> 8) / 16777216.0f - 0.5f);
    }
    for (int o = 0; o < CO; o++) { s = s * 1664525u + 1013904223u; b[o] = (float)(s >> 8) / 16777216.0f; }
    /* same packing the loader does: [co][ci][ky][kx] -> [ci][ky][kx][co] */
    for (int i = 0; i < CI; i++)
        for (int ky = 0; ky < K; ky++)
            for (int kx = 0; kx < K; kx++)
                for (int o = 0; o < CO; o++)
                    wp[((i * K + ky) * K + kx) * CO + o] = w[((o * CI + i) * K + ky) * K + kx];
    c.w = w; c.wp = wp; c.b = b;

    float in[CI * H * W], out_fast[CO * H * W], out_ref[CO * H * W];
    for (int i = 0; i < CI * H * W; i++) {
        s = s * 1664525u + 1013904223u;
        in[i] = ((float)(s >> 8) / 16777216.0f - 0.5f);
    }

    float padbuf[(CI) * (H + 2) * (W + 2)];
    conv_apply(&c, in, out_fast, H, W, padbuf);

    /* reference: for every output element, sum over all taps, reading weights [co][ci][ky][kx] */
    for (int o = 0; o < CO; o++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                double acc = b[o];
                for (int i = 0; i < CI; i++)
                    for (int ky = 0; ky < K; ky++)
                        for (int kx = 0; kx < K; kx++) {
                            int sy = y + ky - K / 2, sx = x + kx - K / 2;
                            if (sy < 0 || sy >= H || sx < 0 || sx >= W) continue;
                            double wv = w[((o * CI + i) * K + ky) * K + kx];
                            acc += wv * (double)in[(i * H + sy) * W + sx];
                        }
                out_ref[(o * H + y) * W + x] = (float)acc;
            }

    double worst = 0;
    for (int i = 0; i < CO * H * W; i++) {
        double d = fabs((double)out_fast[i] - (double)out_ref[i]);
        if (d > worst) worst = d;
    }
    if (worst > 1e-5) {
        fprintf(stderr, "TAE SELFTEST FAIL: conv max|diff| = %.3e\n", worst);
        return -1;
    }
    return 0;
}
#endif

/* ---------- introspection for alternative backends ---------- */

int tae_num_steps(const tae_t *t) { return t ? t->n_mods : 0; }

int tae_in_channels(const tae_t *t) { return t ? t->ch_in : 0; }

int tae_out_channels(const tae_t *t) { return t ? t->ch_out : 0; }

size_t tae_scratch_elems(const tae_t *t, int h, int w) {
    if (!t || h <= 0 || w <= 0) return 0;
    return max_elems(t, h, w);
}

int tae_get_step(const tae_t *t, int idx, tae_step_t *out) {
    if (!t || !out || idx < 0 || idx >= t->n_mods) return -1;
    const module_t *m = &t->mods[idx];
    memset(out, 0, sizeof(*out));

    switch (m->kind) {
    case M_CLAMP:    out->kind = TAE_STEP_CLAMP;    return 0;
    case M_RELU:     out->kind = TAE_STEP_RELU;     return 0;
    case M_UPSAMPLE: out->kind = TAE_STEP_UPSAMPLE; return 0;

    case M_CONV:
        out->kind = TAE_STEP_CONV;
        out->ci = m->conv.ci; out->co = m->conv.co; out->k = m->conv.k;
        out->w[0] = m->conv.wp; out->b[0] = m->conv.b;
        return 0;

    case M_BLOCK:
        out->kind = TAE_STEP_BLOCK;
        out->ci = m->block.ci; out->co = m->block.co; out->k = 3;
        for (int j = 0; j < 3; j++) {
            out->w[j] = m->block.c[j].wp;
            out->b[j] = m->block.c[j].b;
            out->cci[j] = m->block.c[j].ci;
            out->cco[j] = m->block.c[j].co;
        }
        out->skip = m->block.skip_w;
        return 0;
    }
    return -1;
}
