/* h3vk2_dwd_apply.c — see h3vk2_dwd_apply.h. C11, opaque, one implementation. */
#include "h3vk2_dwd_apply.h"
#include "h3vk2_dwd_load.h"
#include "h3vk2_dwd_norm_out.h"
#include "h3vk2_sol_head.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct h3vk2_dwd_decoder {
    h3vk2_dwd_weights   *w;
    h3vk2_sol_head_cfg   head;
    int                  in_ch;
    int                  t_dim;
    float                eps;
    float               *scratch;   /* normed features, grown on demand */
    size_t               scratch_f;
};

static void set_err(char *err, size_t n, const char *fmt, ...)
{
    if (!err || n == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, n, fmt, ap);
    va_end(ap);
}

h3vk2_dwd_decoder *h3vk2_dwd_decoder_open(const char *adapter_path, int in_ch, int t_dim,
                                          float eps, char *err, size_t errlen)
{
    if (!adapter_path || in_ch <= 0 || t_dim <= 0) { set_err(err, errlen, "bad arguments"); return NULL; }

    h3vk2_dwd_decoder *d = calloc(1, sizeof *d);
    if (!d) { set_err(err, errlen, "oom (decoder)"); return NULL; }
    d->in_ch = in_ch;
    d->t_dim = t_dim;
    d->eps   = eps;

    /* The adapter architecture is fixed by the checkpoint family (8 Sol decoder blocks, 2048 wide,
     * 32 heads x 64, ffn 8192, expansion 2x2, and the last 8 of 24 layers so the shift parity is
     * even). Values taken from the adapter's own tensor shapes, asserted by the loader. */
    memset(&d->head, 0, sizeof d->head);
    d->head.dim = 2048;
    d->head.heads = 32;
    d->head.dh = 64;
    d->head.ffn = 8192;
    d->head.nblocks = 8;
    d->head.in_ch = in_ch;
    d->head.eh = 2;
    d->head.ew = 2;
    d->head.block_index_base = 24 - 8;
    d->head.eps = eps;

    d->w = h3vk2_dwd_weights_load(adapter_path, &d->head, eps, err, errlen);
    if (!d->w) { free(d); return NULL; }
    return d;
}

void h3vk2_dwd_decoder_close(h3vk2_dwd_decoder *d)
{
    if (!d) return;
    free(d->scratch);
    h3vk2_dwd_weights_free(d->w);
    free(d);
}

size_t h3vk2_dwd_decoder_bytes(const h3vk2_dwd_decoder *d)
{
    return d ? h3vk2_dwd_weights_bytes(d->w) + d->scratch_f * sizeof(float) : 0;
}

size_t h3vk2_dwd_pixels_needed(const h3vk2_dwd_decoder *d, int t, int h, int w, int *out_frames)
{
    if (!d || t <= 0 || h <= 0 || w <= 0) return 0;
    const int frames = h3vk2_sol_head_frames(t);
    if (out_frames) *out_frames = frames;
    return (size_t)frames * 3u * (size_t)(h * 32) * (size_t)(w * 32);
}

int h3vk2_dwd_decode(h3vk2_dwd_decoder *d,
                     const float *features, const float *t_emb,
                     int t, int h, int w,
                     float *pixels, int *out_frames)
{
    if (!d || !features || !t_emb || !pixels) return -1;
    if (t <= 0 || h <= 0 || w <= 0) return -1;

    const size_t ntok = (size_t)t * (size_t)h * (size_t)w;
    const size_t need = ntok * (size_t)d->in_ch;

    if (d->scratch_f < need) {
        float *grown = realloc(d->scratch, need * sizeof(float));
        if (!grown) return -1;
        d->scratch = grown;
        d->scratch_f = need;
    }
    memcpy(d->scratch, features, need * sizeof(float));

    /* 1. the DWD output norm: layers its own modulation over the raw hidden states */
    const h3vk2_dwd_norm_out_w *nw = h3vk2_dwd_normout_w(d->w);
    h3vk2_dwd_norm_out_cfg ncfg = { d->in_ch, d->t_dim, d->eps };
    h3vk2_dwd_norm_out *no = h3vk2_dwd_norm_out_build(&ncfg, nw, t_emb, 1);
    if (!no) return -1;

    int rc = h3vk2_dwd_norm_out_apply(no, d->scratch, (int)ntok, 0);
    h3vk2_dwd_norm_out_free(no);
    if (rc != 0) return -1;

    /* 2. the Sol-H3 decoder tail: token grid -> pixels */
    h3vk2_sol_head_cfg c = d->head;
    c.t = t;
    c.h = h;
    c.w = w;

    int frames = 0;
    rc = h3vk2_sol_head_forward(&c, h3vk2_dwd_head_w(d->w), d->scratch, pixels, &frames);
    if (rc != 0) return -1;
    if (out_frames) *out_frames = frames;
    return 0;
}
