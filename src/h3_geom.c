/* h3_geom.c — see h3_geom.h. Geometry is read from the file; the compiled values are only used to
 * check it. Everything here is derived from tensor shapes that the safetensors header declares, so a
 * checkpoint of a different width reports itself instead of corrupting memory. */
#include "h3_geom.h"

#include <stdio.h>
#include <string.h>

/* The compile-time expectation lives in one place from now on. These mirror the build's -D values;
 * if a build ever changes them, only this function needs to follow. */
#ifndef H3_EXP_H
#define H3_EXP_H 5376
#endif
#ifndef H3_EXP_IH
#define H3_EXP_IH 7168
#endif
#ifndef H3_EXP_FD
#define H3_EXP_FD 14336
#endif
#ifndef H3_EXP_HEADS
#define H3_EXP_HEADS 56
#endif
#ifndef H3_EXP_HEAD_DIM
#define H3_EXP_HEAD_DIM 128
#endif
#ifndef H3_EXP_TE
#define H3_EXP_TE 8
#endif
#ifndef H3_EXP_LATENT_C
#define H3_EXP_LATENT_C 24
#endif
#ifndef H3_EXP_TEXT_DIM
#define H3_EXP_TEXT_DIM 5120
#endif
#ifndef H3_EXP_BLOCKS
#define H3_EXP_BLOCKS 50
#endif

static const st_tensor_info_t *find(wubumm_st_t *st, const char *name) {
    return name ? wubumm_st_find(st, name) : NULL;
}

static int dims_of(const st_tensor_info_t *ti, int *nd, int64_t *shape, int maxd) {
    if (!ti) return -1;
    *nd = ti->ndim < maxd ? ti->ndim : maxd;
    for (int i = 0; i < *nd; i++) shape[i] = ti->shape[i];
    return 0;
}

void h3_geom_expected(h3_geom_t *out) {
    if (!out) return;
    out->n_blocks = H3_EXP_BLOCKS;
    out->hidden = H3_EXP_H;
    out->ih = H3_EXP_IH;
    out->heads = H3_EXP_HEADS;
    out->head_dim = H3_EXP_HEAD_DIM;
    out->fd = H3_EXP_FD;
    out->text_dim = H3_EXP_TEXT_DIM;
    out->te = H3_EXP_TE;
    /* 18*H, not 6*H: adaln_proj emits 6 parameters for each of the three modalities
     * (video, audio, text) = 18 * 5376 = 96768. Both H3 checkpoints agree on this; the engine slices
     * the modality it needs. Measured from the file 2026-11-29 -- the first version of this
     * expectation said 6*H and the verifier correctly flagged the checker. */
    out->adaln_sz = 18 * H3_EXP_H;
    out->latent_c = H3_EXP_LATENT_C;
}

int h3_geom_from_st(wubumm_st_t *st, h3_geom_t *out) {
    if (!st || !out) return -1;
    memset(out, 0, sizeof(*out));
    int64_t sh[4];
    int nd = 0;

    /* qkv: [3*ih, hidden] */
    const st_tensor_info_t *ti = find(st, "blocks.0.attn.qkv_proj.weight");
    if (!ti || dims_of(ti, &nd, sh, 4) < 0 || nd < 2) {
        fprintf(stderr, "GEOM: missing blocks.0.attn.qkv_proj.weight\n");
        return -1;
    }
    out->hidden = (int)sh[1];
    out->ih = (int)(sh[0] / 3);

    /* fc1: [2*fd, hidden] */
    ti = find(st, "blocks.0.mlp.fc1.weight");
    if (ti && dims_of(ti, &nd, sh, 4) == 0 && nd >= 2) out->fd = (int)(sh[0] / 2);

    /* adaLN projection: [adaln_sz, te] */
    ti = find(st, "blocks.0.adaln_proj.linear.weight");
    if (ti && dims_of(ti, &nd, sh, 4) == 0 && nd >= 2) {
        out->adaln_sz = (int)sh[0];
        out->te = (int)sh[1];
    }

    /* text width from condition_proj: [hidden, text_dim] */
    ti = find(st, "condition_proj.weight");
    if (ti && dims_of(ti, &nd, sh, 4) == 0 && nd >= 2) out->text_dim = (int)sh[1];

    /* head_dim from q_norm: [head_dim], heads = ih / head_dim */
    ti = find(st, "blocks.0.attn.q_norm.weight");
    if (ti && dims_of(ti, &nd, sh, 4) == 0 && nd >= 1 && sh[0] > 0) {
        out->head_dim = (int)sh[0];
        out->heads = out->head_dim ? out->ih / out->head_dim : 0;
    }

    /* latent channels from the patch projection: [hidden, latent_c * 4] (2x2 patch) */
    ti = find(st, "video_patch_proj.weight");
    if (ti && dims_of(ti, &nd, sh, 4) == 0 && nd >= 2) out->latent_c = (int)(sh[1] / 4);

    /* block count: count "blocks.N.attn.qkv_proj.weight" by probing until a gap */
    int n = 0;
    char nm[128];
    for (int i = 0; i < 512; i++) {
        snprintf(nm, sizeof(nm), "blocks.%d.attn.qkv_proj.weight", i);
        if (!find(st, nm)) break;
        n++;
    }
    out->n_blocks = n;
    return 0;
}

void h3_geom_print(const char *label, const h3_geom_t *g) {
    if (!g) return;
    fprintf(stderr,
            "GEOM %-10s blocks=%d hidden=%d ih=%d heads=%d head_dim=%d fd=%d text=%d te=%d adaln=%d latent_c=%d\n",
            label ? label : "", g->n_blocks, g->hidden, g->ih, g->heads, g->head_dim,
            g->fd, g->text_dim, g->te, g->adaln_sz, g->latent_c);
}

/* Compare the file's declared tensor extent against its actual size.
 * WHY: a 14,400-byte truncation at the end of MiniMax-H3-FL2VA-fp16.safetensors corrupted the last
 * two rows of condition_proj (10 non-finite BF16 values), which became 508 NaNs in the refiner and
 * an access violation in block 0 -- hours of the engine being blamed for a half-written download.
 * A short read is not a model property; it is a broken file and must be named as one. */
int h3_geom_check_size(wubumm_st_t *st) {
    if (!st || !st->tensors || st->data_size <= 0) return -1;
    /* NOTE: st->data_size is derived from the ACTUAL file size (file_size - data_offset), so
     * comparing data_offset+data_size with file_size can never fail -- it is the same number. The
     * declaration that matters is in the tensor table: every tensor's (offset + size) must fit
     * inside the data region that actually exists. A file truncated at the end leaves its last
     * tensors declaring extents past the end of the mapping. */
    long long needed = 0;
    int past = 0;
    const st_tensor_info_t *worst = NULL;
    for (int i = 0; i < st->num_tensors; i++) {
        const st_tensor_info_t *t = &st->tensors[i];
        long long end = (long long)t->offset + (long long)t->size;
        if (end > needed) needed = end;
        if (end > (long long)st->data_size) { past++; worst = t; }
    }
    if (needed <= 0) return 0;
    if (past > 0) {
        fprintf(stderr,
                "GEOM TRUNCATED: %s maps %lld bytes of tensor data but the header declares %lld "
                "(%d tensor(s) run past the end, e.g. %s needs %lld more)\n",
                st->path ? st->path : "?", (long long)st->data_size, needed, past,
                worst ? worst->name : "?", needed - (long long)st->data_size);
        return 1;
    }
    return 0;
}

int h3_geom_verify(wubumm_st_t *st, const char *label) {
    h3_geom_t got, exp;
    if (h3_geom_from_st(st, &got) < 0) return -1;
    h3_geom_expected(&exp);
    h3_geom_print("file", &got);
    h3_geom_print("compiled", &exp);

    int bad = 0;
#define CMP(field)                                                        \
    if (got.field != exp.field) {                                         \
        fprintf(stderr, "GEOM MISMATCH %s: file=%d compiled=%d\n",         \
                #field, got.field, exp.field);                            \
        bad++;                                                            \
    }
    CMP(n_blocks)
    CMP(hidden)
    CMP(ih)
    CMP(head_dim)
    CMP(fd)
    CMP(text_dim)
    CMP(te)
    CMP(adaln_sz)
    CMP(latent_c)
#undef CMP
    if (!bad) fprintf(stderr, "GEOM %s: checkpoint matches this build\n", label ? label : "");
    else fprintf(stderr, "GEOM %s: %d field(s) differ from this build\n", label ? label : "", bad);
    return bad ? 1 : 0;
}
