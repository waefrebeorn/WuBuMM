/*
 * wubumm_qwen35.c — Qwen3.5-0.8B GGUF model loader + forward for WuBuMM.
 *
 * Hybrid architecture: 75% Gated DeltaNet (linear) + 25% Full GQA attention.
 * 24 layers total: layers 0,4,8,12,16,20 are full attention; rest are linear.
 * 
 * Loads from Q5_K_M GGUF via wubumm_gguf.c.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "wubumm_gguf.h"
#include "wubumm_gated_delta.h"
#include "wubumm_gqa.h"

/* Qwen3.5-0.8B config */
#define Q35_HIDDEN      1024
#define Q35_LAYERS      24
#define Q35_NUM_QH      8    /* full_attn: num_query_heads */
#define Q35_NUM_KVQH    16   /* linear: num_key_heads = num_value_heads */
#define Q35_NUM_KVGH    2    /* full_attn: num_kv_heads */
#define Q35_QK_HD       128  /* linear_key_head_dim / full qk head_dim */
#define Q35_V_HD        128  /* linear_value_head_dim / full v head_dim */
#define Q35_FFN         3584
#define Q35_GATE_DIM    (Q35_NUM_KVQH * Q35_V_HD)  /* 2048 */

/* Layer types */
#define LAYER_LINEAR    0
#define LAYER_ATTN     1

typedef struct {
    int type;  /* LAYER_LINEAR or LAYER_ATTN */
    
    /* Shared */
    float *norm1, *norm2;
    
    /* Linear attention (Gated DeltaNet) */
    float *wq, *wk, *wv, *wo;
    float *w_gate, *w_beta, *w_alpha;
    float *A_log, *dt_bias;
    float *norm_weight;  /* per-head RMSNorm */
    float *state;        /* [num_kv_heads][v_head_dim][qk_head_dim] */
    
    /* Full GQA attention */
    float *gqa_wq, *gqa_wk, *gqa_wv, *gqa_wo;
    float *k_cache, *v_cache;
    
    /* FFN */
    float *ffn_w1, *ffn_w2, *ffn_w3;  /* gate, up, down */
} q35_layer_t;

typedef struct {
    q35_layer_t layers[Q35_LAYERS];
    float *embed_weight;   /* [vocab, hidden] */
    float *output_norm;    /* [hidden] */
    float *lm_head;        /* [vocab, hidden] */
    int vocab_size;
    gguf_ctx_t *gguf;
} q35_model_t;

/* GGUF tensor name for layer i, weight w */
static const char *linear_weight_names[9] = {
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.linear_gate.weight",
    "self_attn.linear_beta.weight",
    "self_attn.linear_alpha.weight",
    "self_attn.A_log",
    "self_attn.dt_bias"
};

/* Helper: get tensor from GGUF with layer prefix */
static float *get_q35_tensor(gguf_ctx_t *gguf, int layer_idx, const char *suffix) {
    char name[256];
    snprintf(name, sizeof(name), "blocks.%d.%s", layer_idx, suffix);
    float *data = gguf_get_f32(gguf, name);
    if (!data) {
        /* Try alternate naming */
        snprintf(name, sizeof(name), "model.layers.%d.%s", layer_idx, suffix);
        data = gguf_get_f32(gguf, name);
    }
    return data;
}

q35_model_t *q35_load(const char *gguf_path) {
    gguf_ctx_t *gguf = gguf_open(gguf_path);
    if (!gguf) { fprintf(stderr, "q35: failed to open %s\n", gguf_path); return NULL; }
    
    /* List tensors for debugging */
    printf("[q35] GGUF: %lu tensors, %lu kv pairs\n", (unsigned long)gguf->n_tensors, (unsigned long)gguf->n_kv);
    
    /* Print first 20 tensor names to understand naming */
    printf("[q35] First 30 tensors:\n");
    for (uint64_t i = 0; i < gguf->n_tensors && i < 30; i++) {
        printf("  %s: type=%d dims=[", gguf->tensors[i].name, gguf->tensors[i].type);
        for (int j = 0; j < gguf->tensors[i].n_dims; j++)
            printf("%s%lu", j ? "," : "", (unsigned long)gguf->tensors[i].dims[j]);
        printf("]\n");
    }
    
    q35_model_t *m = (q35_model_t *)calloc(1, sizeof(*m));
    m->gguf = gguf;
    
    /* Load embeddings */
    m->embed_weight = gguf_get_f32(gguf, "token_embd.weight");
    if (!m->embed_weight) m->embed_weight = gguf_get_f32(gguf, "model.embed_tokens.weight");
    
    m->output_norm = gguf_get_f32(gguf, "output_norm.weight");
    if (!m->output_norm) m->output_norm = gguf_get_f32(gguf, "model.norm.weight");
    
    m->lm_head = gguf_get_f32(gguf, "output.weight");
    if (!m->lm_head) m->lm_head = gguf_get_f32(gguf, "lm_head.weight");
    
    if (!m->embed_weight || !m->lm_head) {
        fprintf(stderr, "q35: missing embed or lm_head\n");
        /* List all tensors to debug */
        gguf_list_tensors(gguf);
        free(m);
        gguf_close(gguf);
        return NULL;
    }
    
    printf("[q35] embed_weight: %s\n", m->embed_weight ? "OK" : "MISSING");
    printf("[q35] lm_head: %s\n", m->lm_head ? "OK" : "MISSING");
    printf("[q35] output_norm: %s\n", m->output_norm ? "OK" : "MISSING");
    
    /* Load layers */
    for (int l = 0; l < Q35_LAYERS; l++) {
        q35_layer_t *L = &m->layers[l];
        L->type = (l % 4 == 0) ? LAYER_ATTN : LAYER_LINEAR;
        
        /* Shared norms */
        char buf[256];
        snprintf(buf, sizeof(buf), "blocks.%d.attn_norm.weight", l);
        L->norm1 = gguf_get_f32(gguf, buf);
        if (!L->norm1) {
            snprintf(buf, sizeof(buf), "model.layers.%d.input_layernorm.weight", l);
            L->norm1 = gguf_get_f32(gguf, buf);
        }
        
        snprintf(buf, sizeof(buf), "blocks.%d.ffn_norm.weight", l);
        L->norm2 = gguf_get_f32(gguf, buf);
        if (!L->norm2) {
            snprintf(buf, sizeof(buf), "model.layers.%d.post_attention_layernorm.weight", l);
            L->norm2 = gguf_get_f32(gguf, buf);
        }
        
        /* FFN weights */
        snprintf(buf, sizeof(buf), "blocks.%d.ffn_gate.weight", l);
        L->ffn_w1 = gguf_get_f32(gguf, buf);
        if (!L->ffn_w1) {
            snprintf(buf, sizeof(buf), "model.layers.%d.mlp.gate_proj.weight", l);
            L->ffn_w1 = gguf_get_f32(gguf, buf);
        }
        
        snprintf(buf, sizeof(buf), "blocks.%d.ffn_up.weight", l);
        L->ffn_w3 = gguf_get_f32(gguf, buf);
        if (!L->ffn_w3) {
            snprintf(buf, sizeof(buf), "model.layers.%d.mlp.up_proj.weight", l);
            L->ffn_w3 = gguf_get_f32(gguf, buf);
        }
        
        snprintf(buf, sizeof(buf), "blocks.%d.ffn_down.weight", l);
        L->ffn_w2 = gguf_get_f32(gguf, buf);
        if (!L->ffn_w2) {
            snprintf(buf, sizeof(buf), "model.layers.%d.mlp.down_proj.weight", l);
            L->ffn_w2 = gguf_get_f32(gguf, buf);
        }
        
        if (L->type == LAYER_LINEAR) {
            /* Gated DeltaNet weights */
            snprintf(buf, sizeof(buf), "blocks.%d.self_attn.q_proj.weight", l);
            L->wq = gguf_get_f32(gguf, buf);
            if (!L->wq) {
                snprintf(buf, sizeof(buf), "model.layers.%d.self_attn.q_proj.weight", l);
                L->wq = gguf_get_f32(gguf, buf);
            }
            
            snprintf(buf, sizeof(buf), "blocks.%d.self_attn.k_proj.weight", l);
            L->wk = gguf_get_f32(gguf, buf);
            
            snprintf(buf, sizeof(buf), "blocks.%d.self_attn.v_proj.weight", l);
            L->wv = gguf_get_f32(gguf, buf);
            
            snprintf(buf, sizeof(buf), "blocks.%d.self_attn.o_proj.weight", l);
            L->wo = gguf_get_f32(gguf, buf);
            
            /* Allocate state */
            int state_sz = gated_delta_state_size(Q35_NUM_KVQH, Q35_V_HD, Q35_QK_HD);
            L->state = (float *)calloc(state_sz, sizeof(float));
            
            printf("[q35] layer %d: LINEAR (delta) %s%s%s%s state=%dKB\n", l,
                   L->wq ? "Q" : "_", L->wk ? "K" : "_", L->wv ? "V" : "_", L->wo ? "O" : "_",
                   state_sz * 4 / 1024);
        } else {
            /* Full GQA attention weights */
            snprintf(buf, sizeof(buf), "blocks.%d.self_attn.q_proj.weight", l);
            L->gqa_wq = gguf_get_f32(gguf, buf);
            
            snprintf(buf, sizeof(buf), "blocks.%d.self_attn.k_proj.weight", l);
            L->gqa_wk = gguf_get_f32(gguf, buf);
            
            snprintf(buf, sizeof(buf), "blocks.%d.self_attn.v_proj.weight", l);
            L->gqa_wv = gguf_get_f32(gguf, buf);
            
            snprintf(buf, sizeof(buf), "blocks.%d.self_attn.o_proj.weight", l);
            L->gqa_wo = gguf_get_f32(gguf, buf);
            
            printf("[q35] layer %d: FULL_ATTN %s%s%s%s\n", l,
                   L->gqa_wq ? "Q" : "_", L->gqa_wk ? "K" : "_", L->gqa_wv ? "V" : "_", L->gqa_wo ? "O" : "_");
        }
        
        printf("[q35] layer %d: norm1=%s norm2=%s ffn=%s%s%s\n", l,
               L->norm1 ? "OK" : "MISS", L->norm2 ? "OK" : "MISS",
               L->ffn_w1 ? "G" : "_", L->ffn_w3 ? "U" : "_", L->ffn_w2 ? "D" : "_");
    }
    
    return m;
}

void q35_free(q35_model_t *m) {
    if (!m) return;
    for (int l = 0; l < Q35_LAYERS; l++) {
        free(m->layers[l].state);
    }
    if (m->gguf) gguf_close(m->gguf);
    free(m);
}
