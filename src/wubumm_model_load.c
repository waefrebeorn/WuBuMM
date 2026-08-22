/*
 * wubumm_model_load.c — Load Music3 Qwen3-8B LLM weights from raw binary files.
 *
 * Reads BF16 (uint16) weight files exported by export_llm_weights.py and creates
 * a wubumm_model_t using the BF16 fast path.
 */
#include "wubumm_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HIDDEN 4096
#define LAYERS 36
#define Q_HEADS 32
#define KV_HEADS 8
#define HEAD_DIM 128
#define FFN 12288
#define VOCAB 200000

static uint16_t *load_bin_u16(const char *dir, const char *name, size_t expected_n) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if ((size_t)sz != expected_n * sizeof(uint16_t)) {
        fprintf(stderr, "FAIL: %s size %ld != %zu\n", path, sz, expected_n * sizeof(uint16_t));
        fclose(f); return NULL;
    }
    uint16_t *buf = (uint16_t *)malloc(sz);
    if (!buf) { fprintf(stderr, "FAIL: malloc %s (%ld bytes)\n", path, sz); fclose(f); return NULL; }
    fread(buf, 1, sz, f);
    fclose(f);
    return buf;
}

wubumm_model_t *wubumm_model_load(const char *weight_dir, int max_ctx) {
    /* Allocate block pointers: [layers][9] */
    uint16_t **block_w = (uint16_t **)malloc(LAYERS * 9 * sizeof(uint16_t *));
    
    /* Load per-block weights */
    for (int l = 0; l < LAYERS; l++) {
        char nm[256];
        /* Qwen3 block weights: wq, wk, wv, wo, ffn_w1, ffn_w2, ffn_w3, norm1, norm2 */
        snprintf(nm, sizeof(nm), "model_layers_%d_self_attn_q_proj_weight.bin", l);
        block_w[l*9+0] = load_bin_u16(weight_dir, nm, HIDDEN * Q_HEADS * HEAD_DIM);
        snprintf(nm, sizeof(nm), "model_layers_%d_self_attn_k_proj_weight.bin", l);
        block_w[l*9+1] = load_bin_u16(weight_dir, nm, HIDDEN * KV_HEADS * HEAD_DIM);
        snprintf(nm, sizeof(nm), "model_layers_%d_self_attn_v_proj_weight.bin", l);
        block_w[l*9+2] = load_bin_u16(weight_dir, nm, HIDDEN * KV_HEADS * HEAD_DIM);
        snprintf(nm, sizeof(nm), "model_layers_%d_self_attn_o_proj_weight.bin", l);
        block_w[l*9+3] = load_bin_u16(weight_dir, nm, Q_HEADS * HEAD_DIM * HIDDEN);
        snprintf(nm, sizeof(nm), "model_layers_%d_mlp_gate_proj_weight.bin", l);
        block_w[l*9+4] = load_bin_u16(weight_dir, nm, FFN * HIDDEN);
        snprintf(nm, sizeof(nm), "model_layers_%d_mlp_up_proj_weight.bin", l);
        block_w[l*9+5] = load_bin_u16(weight_dir, nm, FFN * HIDDEN);
        snprintf(nm, sizeof(nm), "model_layers_%d_mlp_down_proj_weight.bin", l);
        block_w[l*9+6] = load_bin_u16(weight_dir, nm, HIDDEN * FFN);
        snprintf(nm, sizeof(nm), "model_layers_%d_input_layernorm_weight.bin", l);
        block_w[l*9+7] = load_bin_u16(weight_dir, nm, HIDDEN);
        snprintf(nm, sizeof(nm), "model_layers_%d_post_attention_layernorm_weight.bin", l);
        block_w[l*9+8] = load_bin_u16(weight_dir, nm, HIDDEN);
    }
    
    /* Check all loaded */
    for (int l = 0; l < LAYERS; l++) {
        for (int i = 0; i < 9; i++) {
            if (!block_w[l*9+i]) {
                fprintf(stderr, "FAIL: block[%d][%d]\n", l, i);
                return NULL;
            }
        }
    }
    
    /* Load embedding, final norm, lm_head */
    uint16_t *emb = load_bin_u16(weight_dir, "model_embed_tokens_weight.bin", VOCAB * HIDDEN);
    uint16_t *final_norm = load_bin_u16(weight_dir, "model_norm_weight.bin", HIDDEN);
    uint16_t *lm_head = load_bin_u16(weight_dir, "lm_head_weight.bin", VOCAB * HIDDEN);
    
    if (!emb || !final_norm || !lm_head) {
        fprintf(stderr, "FAIL: emb/norm/lm_head\n");
        return NULL;
    }
    
    /* Allocate KV cache — ONE BAND PER LAYER.
     * Flat buffer = [layers][kv][max_ctx][hd]; model_build_blocks offsets each
     * layer's block to its own band. A single shared band made every layer
     * clobber the others' cached keys (36-layer prefill explosion). */
    size_t cache_size = (size_t)LAYERS * KV_HEADS * max_ctx * HEAD_DIM;
    float *k_cache = (float *)calloc(cache_size, sizeof(float));
    float *v_cache = (float *)calloc(cache_size, sizeof(float));
    
    return wubumm_model_init_bf16(HIDDEN, LAYERS, Q_HEADS, KV_HEADS, HEAD_DIM,
        FFN, VOCAB, max_ctx,
        (const uint16_t **)block_w, emb, final_norm, lm_head,
        k_cache, v_cache);
}
