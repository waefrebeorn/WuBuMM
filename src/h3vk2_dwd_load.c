/* h3vk2_dwd_load.c — see h3vk2_dwd_load.h. C11, opaque state, one implementation. */
#include "h3vk2_dwd_load.h"
#include "h3vk2_wload.h"
#include "wubumm_safetensors.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DWD_PFX "dwd_pixel_refiner."

struct h3vk2_dwd_weights {
    wubumm_st_t        *st;
    h3vk2_wload        *wl;
    h3vk2_sol_head_cfg  cfg;
    h3vk2_sol_head_w    hw;
    h3vk2_sol_w        *blocks;
    h3vk2_dwd_norm_out_w nw;
    float              *arena;      /* one block; field pointers alias into it */
    size_t              arena_f;
    float              *norm_out_eps_slot; /* unused, kept for ABI symmetry */
};

static void set_err(char *err, size_t n, const char *fmt, ...)
{
    if (!err || n == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, n, fmt, ap);
    va_end(ap);
}

/* realloc can move the arena, which would invalidate every pointer already handed out.
 * So the loader never re-allocs: it sizes the arena once from the cfg, then carves it. */
typedef struct { float *base; size_t used, cap; } carve_t;

static float *carve(carve_t *c, size_t count)
{
    if (!c || c->used + count > c->cap) return NULL;
    float *p = c->base + c->used;
    c->used += count;
    return p;
}

static int load_i8_matrix(h3vk2_dwd_weights *w, carve_t *c, const char *name,
                          int rows, int cols, float **out, char *err, size_t errlen)
{
    const void *raw = wubumm_st_get_raw(w->st, name, ST_DTYPE_I8);
    if (!raw) { set_err(err, errlen, "missing I8 tensor %s", name); return -1; }

    char sname[192];
    const size_t nl = strlen(name);
    if (nl + 32 >= sizeof sname) { set_err(err, errlen, "tensor name too long: %s", name); return -1; }
    memcpy(sname, name, nl);
    /* foo.weight -> foo.weight_scale */
    strcpy(sname + nl, "_scale");

    const st_tensor_info_t *si = wubumm_st_find(w->st, sname);
    if (!si) { set_err(err, errlen, "missing scale %s", sname); return -1; }

    float *scale = carve(c, (size_t)rows);
    if (!scale) { set_err(err, errlen, "arena exhausted on scale for %s", name); return -1; }
    if (wubumm_st_get_f32_direct(w->st, sname, scale, rows) != 0) {
        set_err(err, errlen, "scale read failed: %s", sname);
        return -1;
    }

    float *dst = carve(c, (size_t)rows * (size_t)cols);
    if (!dst) { set_err(err, errlen, "arena exhausted on %s", name); return -1; }

    h3vk2_wload_dequant_rows(w->wl, dst, (const int8_t *)raw, scale, rows, cols);
    *out = dst;
    return 0;
}

static int load_f16(h3vk2_dwd_weights *w, carve_t *c, const char *name,
                    int64_t count, float **out, char *err, size_t errlen)
{
    float *dst = carve(c, (size_t)count);
    if (!dst) {
        set_err(err, errlen, "arena exhausted %s (count %lld, used %zu, cap %zu)",
                name, (long long)count, c->used, c->cap);
        return -1;
    }
    if (wubumm_st_get_f16_as_f32(w->st, name, dst, count) != 0) {
        set_err(err, errlen, "missing/invalid F16 tensor %s", name);
        return -1;
    }
    *out = dst;
    return 0;
}

/* F32 tensors are read only for the scale table, which is transient; nothing else is F32. */

static size_t arena_floats_for(const h3vk2_sol_head_cfg *cfg)
{
    const size_t dim = (size_t)cfg->dim;
    const size_t fe  = (size_t)cfg->dim * (size_t)cfg->eh * (size_t)cfg->ew;
    size_t n = 0;
    n += fe * (size_t)cfg->in_ch + fe;              /* feature_expand w + b */
    n += 4 * dim;                                    /* register_tokens */
    n += (size_t)cfg->nblocks * (
            3 * dim * dim + 3 * dim +                /* qkv w + b */
            dim * dim + dim +                        /* out w + b */
            2 * (size_t)cfg->ffn * dim + 2 * (size_t)cfg->ffn +  /* w1 w + b */
            dim * (size_t)cfg->ffn + dim +           /* w2 w + b */
            dim * 4);                                /* norm1/2 + scale1/2 */
    /* The transient int8 scale rows are carved alongside each matrix and must be budgeted exactly:
     * qkv 3*dim, out dim, w1 2*ffn, w2 dim  ->  5*dim + 2*ffn per block. An earlier version
     * under-budgeted these as nb*dim + nb*2*ffn and failed 49,152 floats short on the last tensor. */
    n += (size_t)cfg->nblocks * (5 * dim + 2 * (size_t)cfg->ffn);
    n += dim * 2;                                    /* norm_out w + b */
    n += (size_t)3 * 4 * 256 * dim + 3 * 4 * 256;    /* proj_out w + b */
    n += (size_t)3 * 1 * 256 * dim + 3 * 1 * 256;    /* first_frame_proj_out w + b */
    n += (size_t)2 * (size_t)cfg->in_ch * 8 + 2 * (size_t)cfg->in_ch; /* dwd_norm_out linear w + b (t_dim from file) */
    return n;
}

h3vk2_dwd_weights *h3vk2_dwd_weights_load(const char *adapter_path,
                                          const h3vk2_sol_head_cfg *cfg,
                                          float norm_out_eps,
                                          char *err, size_t errlen)
{
    if (!adapter_path || !cfg) { set_err(err, errlen, "null argument"); return NULL; }
    if (cfg->dim <= 0 || cfg->nblocks <= 0 || cfg->in_ch <= 0 || cfg->ffn <= 0) {
        set_err(err, errlen, "bad cfg (dim=%d nblocks=%d in_ch=%d ffn=%d)",
                cfg->dim, cfg->nblocks, cfg->in_ch, cfg->ffn);
        return NULL;
    }

    h3vk2_dwd_weights *w = calloc(1, sizeof *w);
    if (!w) { set_err(err, errlen, "oom"); return NULL; }
    w->cfg = *cfg;

    w->st = wubumm_st_open(adapter_path);
    if (!w->st) { set_err(err, errlen, "cannot open %s", adapter_path); free(w); return NULL; }

    /* every I8 matrix in these adapters is convrot=true at groupsize 256 (verified in the file).
     * DWD_CONVROT=0 exists to A/B the convention: if the refiner needs un-rotated weights, the current
     * path (weights rotated, activations not) is the wrong half of the pair. */
    w->wl = h3vk2_wload_create(w->st, getenv("DWD_CONVROT") ? atoi(getenv("DWD_CONVROT")) : 1);
    if (!w->wl) { set_err(err, errlen, "wload create failed"); wubumm_st_close(w->st); free(w); return NULL; }

    const size_t need = arena_floats_for(cfg);
    w->arena = calloc(need, sizeof(float));
    if (!w->arena) {
        set_err(err, errlen, "arena oom (%.2f GB)", (double)need * sizeof(float) / 1e9);
        h3vk2_wload_destroy(w->wl); wubumm_st_close(w->st); free(w); return NULL;
    }
    w->arena_f = need;
    carve_t c = { w->arena, 0, need };

    char name[192];
    const int dim = cfg->dim;

    if (load_f16(w, &c, DWD_PFX "feature_expand.weight", (int64_t)dim * cfg->eh * cfg->ew * cfg->in_ch,
                 (float **)&w->hw.fe_w, err, errlen)) goto fail;
    if (load_f16(w, &c, DWD_PFX "feature_expand.bias", dim * cfg->eh * cfg->ew,
                 (float **)&w->hw.fe_b, err, errlen)) goto fail;
    if (load_f16(w, &c, DWD_PFX "register_tokens", 4 * (int64_t)dim,
                 (float **)&w->hw.registers, err, errlen)) goto fail;

    w->blocks = calloc((size_t)cfg->nblocks, sizeof *w->blocks);
    if (!w->blocks) { set_err(err, errlen, "blocks oom"); goto fail; }
    w->hw.blocks = w->blocks;

    for (int bl = 0; bl < cfg->nblocks; bl++) {
        h3vk2_sol_w *b = &w->blocks[bl];

#define SEG(fmt) (snprintf(name, sizeof name, DWD_PFX "blocks.%d." fmt, bl), name)
        float *p = NULL;
        if (load_f16(w, &c, SEG("norm1.weight"), dim, &p, err, errlen)) goto fail;
        b->norm1 = p;
        if (load_f16(w, &c, SEG("norm2.weight"), dim, &p, err, errlen)) goto fail;
        b->norm2 = p;
        if (load_f16(w, &c, SEG("scale1"), dim, &p, err, errlen)) goto fail;
        b->scale1 = p;
        if (load_f16(w, &c, SEG("scale2"), dim, &p, err, errlen)) goto fail;
        b->scale2 = p;

        if (load_i8_matrix(w, &c, SEG("attn.to_qkv.weight"), 3 * dim, dim, &p, err, errlen)) goto fail;
        b->qkv_w = p;
        if (load_f16(w, &c, SEG("attn.to_qkv.bias"), 3 * dim, &p, err, errlen)) goto fail;
        b->qkv_b = p;

        if (load_i8_matrix(w, &c, SEG("attn.to_out.weight"), dim, dim, &p, err, errlen)) goto fail;
        b->out_w = p;
        if (load_f16(w, &c, SEG("attn.to_out.bias"), dim, &p, err, errlen)) goto fail;
        b->out_b = p;

        if (load_i8_matrix(w, &c, SEG("ff.w1.weight"), 2 * cfg->ffn, dim, &p, err, errlen)) goto fail;
        b->w1 = p;
        if (load_f16(w, &c, SEG("ff.w1.bias"), 2 * cfg->ffn, &p, err, errlen)) goto fail;
        b->w1_b = p;

        if (load_i8_matrix(w, &c, SEG("ff.w2.weight"), dim, cfg->ffn, &p, err, errlen)) goto fail;
        b->w2 = p;
        if (load_f16(w, &c, SEG("ff.w2.bias"), dim, &p, err, errlen)) goto fail;
        b->w2_b = p;
#undef SEG
    }

    float *p = NULL;
    if (load_f16(w, &c, DWD_PFX "norm_out.weight", dim, &p, err, errlen)) goto fail;
    w->hw.norm_w = p;
    if (load_f16(w, &c, DWD_PFX "norm_out.bias", dim, &p, err, errlen)) goto fail;
    w->hw.norm_b = p;

    if (load_f16(w, &c, DWD_PFX "proj_out.weight", (int64_t)3 * 4 * 256 * dim, &p, err, errlen)) goto fail;
    w->hw.proj_w = p;
    if (load_f16(w, &c, DWD_PFX "proj_out.bias", 3 * 4 * 256, &p, err, errlen)) goto fail;
    w->hw.proj_b = p;

    if (load_f16(w, &c, DWD_PFX "first_frame_proj_out.weight", (int64_t)3 * 1 * 256 * dim, &p, err, errlen))
        goto fail;
    w->hw.first_w = p;
    if (load_f16(w, &c, DWD_PFX "first_frame_proj_out.bias", 3 * 1 * 256, &p, err, errlen)) goto fail;
    w->hw.first_b = p;

    /* the outer modulated norm: linear is F16 [2*in_ch][t_dim] */
    {
        const st_tensor_info_t *si = wubumm_st_find(w->st, "dwd_norm_out.linear.weight");
        if (!si || si->ndim != 2) { set_err(err, errlen, "dwd_norm_out.linear.weight missing/not 2-D"); goto fail; }
        const int rows = (int)si->shape[0];
        const int cols = (int)si->shape[1];
        if (rows != 2 * cfg->in_ch) {
            set_err(err, errlen, "dwd_norm_out rows %d != 2*in_ch %d", rows, 2 * cfg->in_ch);
            goto fail;
        }
        if (load_f16(w, &c, "dwd_norm_out.linear.weight", (int64_t)rows * cols,
                     (float **)&w->nw.linear_w, err, errlen)) goto fail;
        if (load_f16(w, &c, "dwd_norm_out.linear.bias", rows, (float **)&w->nw.linear_b, err, errlen)) goto fail;
    }

    (void)norm_out_eps; /* carried in the cfg the caller keeps; the norm-out handle takes its own copy */

    /* Self-audit: the carve must consume the budget exactly. Any future slip in the sizing
     * arithmetic becomes a loud load failure instead of a silent under-allocation. */
    if (c.used != need) {
        set_err(err, errlen, "arena accounting mismatch: carved %zu of %zu floats", c.used, need);
        goto fail;
    }
    return w;

fail:
    h3vk2_dwd_weights_free(w);
    return NULL;
}

void h3vk2_dwd_weights_free(h3vk2_dwd_weights *w)
{
    if (!w) return;
    free(w->blocks);
    free(w->arena);
    if (w->wl) h3vk2_wload_destroy(w->wl);
    if (w->st) wubumm_st_close(w->st);
    free(w);
}

const h3vk2_sol_head_w     *h3vk2_dwd_head_w(const h3vk2_dwd_weights *w)     { return w ? &w->hw : NULL; }
const h3vk2_dwd_norm_out_w *h3vk2_dwd_normout_w(const h3vk2_dwd_weights *w) { return w ? &w->nw : NULL; }
const h3vk2_sol_head_cfg   *h3vk2_dwd_cfg(const h3vk2_dwd_weights *w)        { return w ? &w->cfg : NULL; }
size_t h3vk2_dwd_weights_bytes(const h3vk2_dwd_weights *w)                  { return w ? w->arena_f * sizeof(float) : 0; }
