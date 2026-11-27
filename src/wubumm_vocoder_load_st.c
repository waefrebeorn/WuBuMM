/*
 * wubumm_vocoder_load_st.c — Load Music3 Flow-VAE vocoder from safetensors.
 *
 * Reads diffusion_pytorch_model.safetensors (HF format) directly.
 * Fuses weight_norm (weight_g [C,1,1], weight_v [C,...]) into plain weights.
 */
#include "wubumm_vocoder.h"
#include "wubumm_st.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#define LATENT_CH 128
#define DEC_IN_DIM 1024
#define DEC_HIDDEN 1536

static int upsample[4] = {8, 8, 4, 2};

static char **find_st(const char *dir, int *n) {
    char pat[1024]; snprintf(pat, sizeof(pat), "%s\\*.safetensors", dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) { *n = 0; return NULL; }
    char **p = NULL; *n = 0;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        p = realloc(p, (*n + 1) * sizeof(char *));
        p[*n] = malloc(1024);
        snprintf(p[*n], 1024, "%s\\%s", dir, fd.cFileName);
        (*n)++;
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    return p;
}

static float *load_f32(char **st, int n, const char *name, uint64_t elems) {
    for (int i = 0; i < n; i++) {
        wst_ctx_t *c = wst_open(st[i]);
        if (!c) continue;
        const wst_tensor_t *t = wst_find_tensor(c, name);
        if (t) {
            float *buf = malloc(elems * sizeof(float));
            wst_read_tensor_f32(c, t, buf);
            wst_close(c);
            return buf;
        }
        wst_close(c);
    }
    return NULL;
}

/* Fuse weight_norm where g:[C,1,1], v:[C,M,K] → out:[C,M,K] */
static float *fuse_wn(float *g, float *v, int C, int M, int K) {
    int stride = M * K;
    float *out = malloc((size_t)C * stride * sizeof(float));
    for (int c = 0; c < C; c++) {
        float norm = 0;
        for (int j = 0; j < stride; j++) norm += v[c*stride+j] * v[c*stride+j];
        norm = sqrtf(norm + 1e-12f);
        float s = g[c] / norm;
        for (int j = 0; j < stride; j++) out[c*stride+j] = v[c*stride+j] * s;
    }
    return out;
}

wubumm_vocoder_t *wubumm_vocoder_load_st(const char *dir, int max_samples) {
    int n = 0;
    char **st = find_st(dir, &n);
    if (!n) { fprintf(stderr, "vocoder_load_st: no files in %s\n", dir); return NULL; }
    fprintf(stderr, "vocoder_load_st: %d file(s)\n", n);

    wubumm_vocoder_t *v = wubumm_vocoder_create(NULL, max_samples);
    if (!v) return NULL;

    /* dec_in_proj: no weight_norm */
    v->dec_in_w = load_f32(st, n, "dec_in_proj.weight", DEC_IN_DIM * (LATENT_CH/2));
    v->dec_in_b = load_f32(st, n, "dec_in_proj.bias", DEC_IN_DIM);

    /* conv_in: wn, g:[1536,1,1], v:[1536,1024,7] */
    float *cg = load_f32(st, n, "conv_in.weight_g", DEC_HIDDEN);
    float *cv = load_f32(st, n, "conv_in.weight_v", DEC_HIDDEN * DEC_IN_DIM * 7);
    if (cg && cv) v->conv_in_w = fuse_wn(cg, cv, DEC_HIDDEN, DEC_IN_DIM, 7);
    free(cg); free(cv);
    v->conv_in_b = load_f32(st, n, "conv_in.bias", DEC_HIDDEN);

    /* conv_out: wn, g:[1,1,1], v:[1,96,7] */
    float *coutg = load_f32(st, n, "conv_out.weight_g", 1);
    float *coutv = load_f32(st, n, "conv_out.weight_v", 1 * 96 * 7);
    if (coutg && coutv) v->conv_out_w = fuse_wn(coutg, coutv, 1, 96, 7);
    free(coutg); free(coutv);
    v->conv_out_b = load_f32(st, n, "conv_out.bias", 1);

    /* snake_out */
    v->snake_out_a = load_f32(st, n, "snake_out.alpha", 96);

    fprintf(stderr, "  voc: structural done\n");

    /* Per-block */
    for (int s = 0; s < 4; s++) {
        int C_in = DEC_HIDDEN >> s;     /* 1536, 768, 384, 192 */
        int C_out = DEC_HIDDEN >> (s+1); /* 768, 384, 192, 96 */
        int K = 2 * upsample[s];        /* 16, 16, 8, 4 */
        char nm[256];

        fprintf(stderr, "  voc block %d: C_in=%d C_out=%d K=%d\n", s, C_in, C_out, K);

        /* snake1 alpha: [1, C_in, 1] → C_in */
        snprintf(nm, sizeof(nm), "blocks.%d.snake1.alpha", s);
        v->blocks[s].snake_a = load_f32(st, n, nm, C_in);

        /* conv_t1: wn, g:[C_in,1,1], v:[C_in,C_out,K] */
        snprintf(nm, sizeof(nm), "blocks.%d.conv_t1.weight_g", s);
        float *upg = load_f32(st, n, nm, C_in);
        snprintf(nm, sizeof(nm), "blocks.%d.conv_t1.weight_v", s);
        float *upv = load_f32(st, n, nm, C_in * C_out * K);
        if (upg && upv) v->blocks[s].up_w = fuse_wn(upg, upv, C_in, C_out, K);
        free(upg); free(upv);
        snprintf(nm, sizeof(nm), "blocks.%d.conv_t1.bias", s);
        v->blocks[s].up_b = load_f32(st, n, nm, C_out);

        /* 3 res units */
        for (int r = 0; r < 3; r++) {
            snprintf(nm, sizeof(nm), "blocks.%d.res_unit%d.snake1.alpha", s, r+1);
            v->blocks[s].res[r].snake1_a = load_f32(st, n, nm, C_out);
            snprintf(nm, sizeof(nm), "blocks.%d.res_unit%d.snake2.alpha", s, r+1);
            v->blocks[s].res[r].snake2_a = load_f32(st, n, nm, C_out);

            /* conv1: wn, g:[C_out,1,1], v:[C_out,C_out,7] */
            snprintf(nm, sizeof(nm), "blocks.%d.res_unit%d.conv1.weight_g", s, r+1);
            float *c1g = load_f32(st, n, nm, C_out);
            snprintf(nm, sizeof(nm), "blocks.%d.res_unit%d.conv1.weight_v", s, r+1);
            float *c1v = load_f32(st, n, nm, C_out * C_out * 7);
            if (c1g && c1v) v->blocks[s].res[r].c1_w = fuse_wn(c1g, c1v, C_out, C_out, 7);
            free(c1g); free(c1v);
            snprintf(nm, sizeof(nm), "blocks.%d.res_unit%d.conv1.bias", s, r+1);
            v->blocks[s].res[r].c1_b = load_f32(st, n, nm, C_out);

            /* conv2: wn, g:[C_out,1,1], v:[C_out,C_out,1] */
            snprintf(nm, sizeof(nm), "blocks.%d.res_unit%d.conv2.weight_g", s, r+1);
            float *c2g = load_f32(st, n, nm, C_out);
            snprintf(nm, sizeof(nm), "blocks.%d.res_unit%d.conv2.weight_v", s, r+1);
            float *c2v = load_f32(st, n, nm, C_out * C_out);
            if (c2g && c2v) v->blocks[s].res[r].c2_w = fuse_wn(c2g, c2v, C_out, C_out, 1);
            free(c2g); free(c2v);
            snprintf(nm, sizeof(nm), "blocks.%d.res_unit%d.conv2.bias", s, r+1);
            v->blocks[s].res[r].c2_b = load_f32(st, n, nm, C_out);
        }
    }

    for (int i = 0; i < n; i++) free(st[i]);
    free(st);
    fprintf(stderr, "vocoder_load_st: READY\n");
    return v;
}
