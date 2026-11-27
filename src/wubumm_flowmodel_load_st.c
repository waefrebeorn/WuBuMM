/*
 * wubumm_flowmodel_load_st.c — Load Music3 flow transformer from safetensors.
 *
 * Reads HF-format diffusion_pytorch_model.safetensors directly.
 * Maps transformer_blocks.{i}.* → C11 wubumm_flowmodel_t via init().
 */
#include "wubumm_flowmodel.h"
#include "wubumm_st.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#define D 2048
#define LAYERS 36
#define IC 128
#define COND 2048
#define FF 8192
#define FOURIER 256
#define HEADS 32
#define HDIM 64
#define ROT 32

static char **find_st_files(const char *dir, int *out_count) {
    char pattern[1024];
    snprintf(pattern, sizeof(pattern), "%s\\*.safetensors", dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) { *out_count = 0; return NULL; }
    int count = 0;
    char **paths = NULL;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        paths = realloc(paths, (count + 1) * sizeof(char *));
        paths[count] = malloc(1024);
        snprintf(paths[count], 1024, "%s\\%s", dir, fd.cFileName);
        count++;
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    for (int i = 0; i < count - 1; i++)
        for (int j = i + 1; j < count; j++)
            if (strcmp(paths[i], paths[j]) > 0) {
                char *tmp = paths[i]; paths[i] = paths[j]; paths[j] = tmp;
            }
    *out_count = count;
    return paths;
}

static float *load_f32(char **st_files, int n_files, const char *name, uint64_t expected_n) {
    for (int i = 0; i < n_files; i++) {
        wst_ctx_t *ctx = wst_open(st_files[i]);
        if (!ctx) continue;
        const wst_tensor_t *t = wst_find_tensor(ctx, name);
        if (t) {
            float *buf = (float *)malloc(expected_n * sizeof(float));
            if (t->dtype == WST_F32) {
                const float *raw = (const float *)wst_tensor_raw(ctx, t);
                memcpy(buf, raw, expected_n * sizeof(float));
            } else {
                wst_read_tensor_f32(ctx, t, buf);
            }
            wst_close(ctx);
            return buf;
        }
        wst_close(ctx);
    }
    return NULL;
}

wubumm_flowmodel_t *wubumm_flowmodel_load_st(const char *model_dir, int max_len) {
    int n_files = 0;
    char **st_files = find_st_files(model_dir, &n_files);
    if (n_files == 0) {
        fprintf(stderr, "flowmodel_load_st: no safetensors in %s\n", model_dir);
        return NULL;
    }
    fprintf(stderr, "flowmodel_load_st: %d shard(s)\n", n_files);
    
    int concat = 2 * IC + COND;
    
    /* Structural weights (F32) */
    fprintf(stderr, "  Loading structural weights...\n");
    float *pre_conv = load_f32(st_files, n_files, "preprocess_conv.weight", concat * concat);
    float *proj_in = load_f32(st_files, n_files, "proj_in.weight", D * concat);
    float *time_proj = load_f32(st_files, n_files, "time_proj.weight", FOURIER / 2);
    float *time_w1 = load_f32(st_files, n_files, "time_embed.linear_1.weight", D * FOURIER);
    float *time_b1 = load_f32(st_files, n_files, "time_embed.linear_1.bias", D);
    float *time_w2 = load_f32(st_files, n_files, "time_embed.linear_2.weight", D * D);
    float *time_b2 = load_f32(st_files, n_files, "time_embed.linear_2.bias", D);
    float *proj_out = load_f32(st_files, n_files, "proj_out.weight", IC * D);
    float *post_conv = load_f32(st_files, n_files, "postprocess_conv.weight", IC * IC);
    
    /* Per-block arrays */
    const float **blk = (const float **)calloc(LAYERS * 6, sizeof(float *));
    const float **norms = (const float **)calloc(LAYERS * 4, sizeof(float *));
    const float **fbias = (const float **)calloc(LAYERS * 2, sizeof(float *));
    
    for (int l = 0; l < LAYERS; l++) {
        char nm[256];
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn.to_q.weight", l);
        blk[l*6+0] = load_f32(st_files, n_files, nm, D*D);
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn.to_k.weight", l);
        blk[l*6+1] = load_f32(st_files, n_files, nm, D*D);
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn.to_v.weight", l);
        blk[l*6+2] = load_f32(st_files, n_files, nm, D*D);
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.attn.to_out.0.weight", l);
        blk[l*6+3] = load_f32(st_files, n_files, nm, D*D);
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.ff_in.weight", l);
        blk[l*6+4] = load_f32(st_files, n_files, nm, 2*FF*D);
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.ff_out.weight", l);
        blk[l*6+5] = load_f32(st_files, n_files, nm, D*FF);
        
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.norm1.weight", l);
        norms[l*4+0] = load_f32(st_files, n_files, nm, D);
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.norm1.bias", l);
        norms[l*4+1] = load_f32(st_files, n_files, nm, D);
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.norm2.weight", l);
        norms[l*4+2] = load_f32(st_files, n_files, nm, D);
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.norm2.bias", l);
        norms[l*4+3] = load_f32(st_files, n_files, nm, D);
        
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.ff_in.bias", l);
        fbias[l*2+0] = load_f32(st_files, n_files, nm, 2*FF);
        snprintf(nm, sizeof(nm), "transformer_blocks.%d.ff_out.bias", l);
        fbias[l*2+1] = load_f32(st_files, n_files, nm, D);
        
        if (l % 6 == 0)
            fprintf(stderr, "  Block %d/36\n", l);
    }
    
    /* Cleanup */
    for (int i = 0; i < n_files; i++) free(st_files[i]);
    free(st_files);
    
    wubumm_flowmodel_t *m = wubumm_flowmodel_init(
        IC, COND, D, LAYERS, HEADS, HDIM, FF, ROT, max_len,
        pre_conv, proj_in, time_w1, time_b1, time_w2, time_b2, time_proj,
        proj_out, post_conv, blk, norms, fbias);
    
    if (!m) {
        fprintf(stderr, "flowmodel_load_st: init failed\n");
        return NULL;
    }
    
    fprintf(stderr, "flowmodel_load_st: READY (%d blocks, D=%d, FF=%d)\n", LAYERS, D, FF);
    return m;
}
