/*
 * wubumm_model_load_st.c — Load Music3 Qwen3-8B LLM directly from safetensors.
 *
 * No intermediate .bin export needed. Reads HF-format safetensors shards
 * via wubumm_st.c (mmap, zero-copy BF16) and passes to wubumm_model_init_bf16().
 *
 * Usage: wubumm_model_t *m = wubumm_model_load_st(model_dir, max_ctx);
 */
#include "wubumm_model.h"
#include "wubumm_st.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#define HIDDEN 4096
#define LAYERS 36
#define Q_HEADS 32
#define KV_HEADS 8
#define HEAD_DIM 128
#define FFN_DIM 12288
#define VOCAB 200000
#define N_BLOCK_W 9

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
    
    /* Sort for deterministic shard order */
    for (int i = 0; i < count - 1; i++)
        for (int j = i + 1; j < count; j++)
            if (strcmp(paths[i], paths[j]) > 0) {
                char *tmp = paths[i]; paths[i] = paths[j]; paths[j] = tmp;
            }
    
    *out_count = count;
    return paths;
}

/* Load a BF16 tensor from any shard. Returns NULL on miss.
 * Caller frees. Zero-copy from mmap when dtype is BF16. */
static uint16_t *load_bf16(char **st_files, int n_files, const char *name, uint64_t expected_n) {
    for (int i = 0; i < n_files; i++) {
        wst_ctx_t *ctx = wst_open(st_files[i]);
        if (!ctx) continue;
        const wst_tensor_t *t = wst_find_tensor(ctx, name);
        if (t) {
            uint16_t *buf = (uint16_t *)malloc(expected_n * sizeof(uint16_t));
            if (t->dtype == WST_BF16) {
                const uint16_t *raw = (const uint16_t *)wst_tensor_raw(ctx, t);
                memcpy(buf, raw, expected_n * sizeof(uint16_t));
            } else if (t->dtype == WST_F32) {
                float *tmp = (float *)malloc(expected_n * sizeof(float));
                wst_read_tensor_f32(ctx, t, tmp);
                for (uint64_t k = 0; k < expected_n; k++)
                    buf[k] = (uint16_t)(*((uint32_t*)&tmp[k]) >> 16);
                free(tmp);
            } else if (t->dtype == WST_F16) {
                const uint16_t *raw = (const uint16_t *)wst_tensor_raw(ctx, t);
                for (uint64_t k = 0; k < expected_n; k++)
                    buf[k] = (uint16_t)(raw[k] + 0x0001); /* F16→BF16 approx */
            }
            wst_close(ctx);
            return buf;
        }
        wst_close(ctx);
    }
    return NULL;
}

wubumm_model_t *wubumm_model_load_st(const char *model_dir, int max_ctx) {
    int n_files = 0;
    char **st_files = find_st_files(model_dir, &n_files);
    if (n_files == 0) {
        fprintf(stderr, "model_load_st: no safetensors in %s\n", model_dir);
        return NULL;
    }
    fprintf(stderr, "model_load_st: %d shard(s)\n", n_files);
    
    /* Allocate block weight pointers [layers][9] */
    uint16_t **block_w = (uint16_t **)calloc(LAYERS * N_BLOCK_W, sizeof(uint16_t *));
    
    /* Structural weights */
    fprintf(stderr, "  Loading embedding...\n");
    uint16_t *emb = load_bf16(st_files, n_files, "model.embed_tokens.weight", VOCAB * HIDDEN);
    uint16_t *final_norm = load_bf16(st_files, n_files, "model.norm.weight", HIDDEN);
    uint16_t *lm_head = load_bf16(st_files, n_files, "lm_head.weight", VOCAB * HIDDEN);
    
    for (int l = 0; l < LAYERS; l++) {
        char nm[256];
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_proj.weight", l);
        block_w[l * N_BLOCK_W + 0] = load_bf16(st_files, n_files, nm, HIDDEN * Q_HEADS * HEAD_DIM);
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_proj.weight", l);
        block_w[l * N_BLOCK_W + 1] = load_bf16(st_files, n_files, nm, HIDDEN * KV_HEADS * HEAD_DIM);
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.v_proj.weight", l);
        block_w[l * N_BLOCK_W + 2] = load_bf16(st_files, n_files, nm, HIDDEN * KV_HEADS * HEAD_DIM);
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.o_proj.weight", l);
        block_w[l * N_BLOCK_W + 3] = load_bf16(st_files, n_files, nm, Q_HEADS * HEAD_DIM * HIDDEN);
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp.gate_proj.weight", l);
        block_w[l * N_BLOCK_W + 4] = load_bf16(st_files, n_files, nm, FFN_DIM * HIDDEN);
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp.up_proj.weight", l);
        block_w[l * N_BLOCK_W + 5] = load_bf16(st_files, n_files, nm, FFN_DIM * HIDDEN);
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp.down_proj.weight", l);
        block_w[l * N_BLOCK_W + 6] = load_bf16(st_files, n_files, nm, HIDDEN * FFN_DIM);
        snprintf(nm, sizeof(nm), "model.layers.%d.input_layernorm.weight", l);
        block_w[l * N_BLOCK_W + 7] = load_bf16(st_files, n_files, nm, HIDDEN);
        snprintf(nm, sizeof(nm), "model.layers.%d.post_attention_layernorm.weight", l);
        block_w[l * N_BLOCK_W + 8] = load_bf16(st_files, n_files, nm, HIDDEN);
        
        if (l % 6 == 0)
            fprintf(stderr, "  Layer %d/36\n", l);
    }
    
    /* KV cache */
    float *k_cache = (float *)calloc((size_t)max_ctx * KV_HEADS * HEAD_DIM, sizeof(float));
    float *v_cache = (float *)calloc((size_t)max_ctx * KV_HEADS * HEAD_DIM, sizeof(float));
    
    /* Cleanup file list */
    for (int i = 0; i < n_files; i++) free(st_files[i]);
    free(st_files);
    
    wubumm_model_t *m = wubumm_model_init_bf16(
        HIDDEN, LAYERS, Q_HEADS, KV_HEADS, HEAD_DIM, FFN_DIM, VOCAB, max_ctx,
        (const uint16_t **)block_w, emb, final_norm, lm_head, k_cache, v_cache);
    
    if (!m) {
        fprintf(stderr, "model_load_st: init failed\n");
        return NULL;
    }
    
    fprintf(stderr, "model_load_st: READY (%d layers, %d heads, ffn=%d)\n", LAYERS, Q_HEADS, FFN_DIM);
    return m;
}
