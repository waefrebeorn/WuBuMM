/*
 * h3_text_conditioning.c — Text conditioning pipeline for H3 DiT
 * Loads condition_proj + token_refiner from safetensors checkpoint.
 *
 * Pipeline: text_embeddings [text_len, 5120]
 *         -> condition_proj (Linear 5120->5376) [text_len, 5376]
 *         -> token_refiner (2-layer transformer) [text_len, 5376]
 *         -> refined embeddings [text_len, 5376]
 *
 * Build with: cl /O2 /std:c11 /I src /c h3_text_conditioning.c
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "wubumm_safetensors.h"

#define H       5376
#define TEXT_DIM 5120
#define HEADS   56
#define HDIM    128
#define FD      14336
#define REFINER_LAYERS 2

/* Token refiner state */
typedef struct {
    /* condition_proj */
    float *cond_w;  /* [H, TEXT_DIM] */
    float *cond_b;  /* [H] */
    
    /* token_refiner blocks */
    float *ref_norm1[REFINER_LAYERS];   /* [H] each */
    float *ref_norm2[REFINER_LAYERS];   /* [H] each */
    float *ref_qkv[REFINER_LAYERS];     /* [3*H, H] each */
    float *ref_out[REFINER_LAYERS];     /* [H, IH] each */
    float *ref_qn[REFINER_LAYERS];      /* [HDIM] each */
    float *ref_kn[REFINER_LAYERS];      /* [HDIM] each */
    float *ref_fc1[REFINER_LAYERS];     /* [2*FD, H] each */
    float *ref_fc2[REFINER_LAYERS];     /* [H, FD] each */
    float *ref_final_norm;              /* [H] */
} TextConditioner;

/* ── helpers ── */

static void rmsnorm(float *out, const float *x, const float *w, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += x[i] * x[i];
    float scale = 1.0f / sqrtf(sum / n + 1e-5f);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * (1.0f + w[i]);
}

static void rmsnorm_noweight(float *out, const float *x, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += x[i] * x[i];
    float scale = 1.0f / sqrtf(sum / n + 1e-5f);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale;
}

static void linear_layer(float *out, const float *in, const float *w, const float *b,
                         int out_dim, int in_dim) {
    for (int o = 0; o < out_dim; o++) {
        float sum = b ? b[o] : 0.0f;
        for (int i = 0; i < in_dim; i++)
            sum += in[i] * w[o * in_dim + i];
        out[o] = sum;
    }
}

/* ── API ── */

int h3tc_init(TextConditioner *tc, wubumm_st_t *st) {
    memset(tc, 0, sizeof(*tc));
    
    /* condition_proj: BF16 [H, TEXT_DIM] */
    int64_t elems;
    float *tmp = wubumm_st_get_f32(st, "condition_proj.weight", &elems);
    if (!tmp || elems != (int64_t)H * TEXT_DIM) {
        fprintf(stderr, "TC: condition_proj.weight not found or wrong size\n");
        return -1;
    }
    tc->cond_w = (float *)malloc((size_t)elems * sizeof(float));
    memcpy(tc->cond_w, tmp, (size_t)elems * sizeof(float));
    free(tmp);
    
    tmp = wubumm_st_get_f32(st, "condition_proj.bias", &elems);
    if (!tmp || elems != H) {
        fprintf(stderr, "TC: condition_proj.bias not found\n");
        free(tc->cond_w);
        return -1;
    }
    tc->cond_b = (float *)malloc((size_t)elems * sizeof(float));
    memcpy(tc->cond_b, tmp, (size_t)elems * sizeof(float));
    free(tmp);
    
    fprintf(stderr, "TC: condition_proj loaded [%d, %d]\n", H, TEXT_DIM);
    
    /* token_refiner blocks */
    for (int l = 0; l < REFINER_LAYERS; l++) {
        char name[256];
        
        snprintf(name, 256, "token_refiner.blocks.%d.norm1.weight", l);
        tmp = wubumm_st_get_f32(st, name, &elems);
        if (!tmp || elems != H) { fprintf(stderr, "TC: %s not found\n", name); return -1; }
        tc->ref_norm1[l] = (float *)malloc((size_t)elems * sizeof(float));
        memcpy(tc->ref_norm1[l], tmp, (size_t)elems * sizeof(float));
        free(tmp);
        
        snprintf(name, 256, "token_refiner.blocks.%d.norm2.weight", l);
        tmp = wubumm_st_get_f32(st, name, &elems);
        if (!tmp || elems != H) { fprintf(stderr, "TC: %s not found\n", name); return -1; }
        tc->ref_norm2[l] = (float *)malloc((size_t)elems * sizeof(float));
        memcpy(tc->ref_norm2[l], tmp, (size_t)elems * sizeof(float));
        free(tmp);
        
        snprintf(name, 256, "token_refiner.blocks.%d.attn.qkv_proj.weight", l);
        tmp = wubumm_st_get_f32(st, name, &elems);
        /* qkv_proj is [3*IH, H] where IH = HEADS*HDIM = 7168 */
        if (!tmp || elems != (int64_t)3 * HEADS * HDIM * H) { fprintf(stderr, "TC: %s not found (elems=%lld)\n", name, (long long)elems); return -1; }
        tc->ref_qkv[l] = (float *)malloc((size_t)elems * sizeof(float));
        memcpy(tc->ref_qkv[l], tmp, (size_t)elems * sizeof(float));
        free(tmp);
        
        snprintf(name, 256, "token_refiner.blocks.%d.attn.out_proj.weight", l);
        tmp = wubumm_st_get_f32(st, name, &elems);
        /* out_proj is [H, IH] where IH = HEADS*HDIM */
        if (!tmp || elems != (int64_t)H * HEADS * HDIM) { fprintf(stderr, "TC: %s not found (elems=%lld)\n", name, (long long)elems); return -1; }
        tc->ref_out[l] = (float *)malloc((size_t)elems * sizeof(float));
        memcpy(tc->ref_out[l], tmp, (size_t)elems * sizeof(float));
        free(tmp);
        
        snprintf(name, 256, "token_refiner.blocks.%d.attn.q_norm.weight", l);
        tmp = wubumm_st_get_f32(st, name, &elems);
        if (!tmp || elems != HDIM) { fprintf(stderr, "TC: %s not found\n", name); return -1; }
        tc->ref_qn[l] = (float *)malloc((size_t)elems * sizeof(float));
        memcpy(tc->ref_qn[l], tmp, (size_t)elems * sizeof(float));
        free(tmp);
        
        snprintf(name, 256, "token_refiner.blocks.%d.attn.k_norm.weight", l);
        tmp = wubumm_st_get_f32(st, name, &elems);
        if (!tmp || elems != HDIM) { fprintf(stderr, "TC: %s not found\n", name); return -1; }
        tc->ref_kn[l] = (float *)malloc((size_t)elems * sizeof(float));
        memcpy(tc->ref_kn[l], tmp, (size_t)elems * sizeof(float));
        free(tmp);
        
        snprintf(name, 256, "token_refiner.blocks.%d.mlp.fc1.weight", l);
        tmp = wubumm_st_get_f32(st, name, &elems);
        if (!tmp || elems != (int64_t)2 * FD * H) { fprintf(stderr, "TC: %s not found\n", name); return -1; }
        tc->ref_fc1[l] = (float *)malloc((size_t)elems * sizeof(float));
        memcpy(tc->ref_fc1[l], tmp, (size_t)elems * sizeof(float));
        free(tmp);
        
        snprintf(name, 256, "token_refiner.blocks.%d.mlp.fc2.weight", l);
        tmp = wubumm_st_get_f32(st, name, &elems);
        if (!tmp || elems != (int64_t)H * FD) { fprintf(stderr, "TC: %s not found\n", name); return -1; }
        tc->ref_fc2[l] = (float *)malloc((size_t)elems * sizeof(float));
        memcpy(tc->ref_fc2[l], tmp, (size_t)elems * sizeof(float));
        free(tmp);
        
        fprintf(stderr, "TC: token_refiner block %d loaded\n", l);
    }
    
    /* final_norm */
    tmp = wubumm_st_get_f32(st, "token_refiner.final_norm.weight", &elems);
    if (!tmp || elems != H) { fprintf(stderr, "TC: final_norm not found\n"); return -1; }
    tc->ref_final_norm = (float *)malloc((size_t)elems * sizeof(float));
    memcpy(tc->ref_final_norm, tmp, (size_t)elems * sizeof(float));
    free(tmp);
    
    fprintf(stderr, "TC: all weights loaded OK\n");
    return 0;
}

void h3tc_free(TextConditioner *tc) {
    free(tc->cond_w); free(tc->cond_b);
    for (int l = 0; l < REFINER_LAYERS; l++) {
        free(tc->ref_norm1[l]); free(tc->ref_norm2[l]);
        free(tc->ref_qkv[l]); free(tc->ref_out[l]);
        free(tc->ref_qn[l]); free(tc->ref_kn[l]);
        free(tc->ref_fc1[l]); free(tc->ref_fc2[l]);
    }
    free(tc->ref_final_norm);
    memset(tc, 0, sizeof(*tc));
}

/* Apply condition_proj: [text_len, TEXT_DIM] -> [text_len, H] */
void h3tc_cond_proj(TextConditioner *tc, float *out, const float *text_emb, int text_len) {
    for (int t = 0; t < text_len; t++)
        linear_layer(out + (size_t)t * H, text_emb + (size_t)t * TEXT_DIM,
                     tc->cond_w, tc->cond_b, H, TEXT_DIM);
}

/* Apply token_refiner: [text_len, H] -> [text_len, H] (in-place safe) */
void h3tc_refine(TextConditioner *tc, float *emb, int text_len) {
    int IH = HEADS * HDIM;  /* 7168 */
    size_t x_bytes = (size_t)text_len * H * sizeof(float);
    float *tmp = (float *)malloc(x_bytes);
    float *q_buf = (float *)malloc((size_t)text_len * IH * sizeof(float));
    float *k_buf = (float *)malloc((size_t)text_len * IH * sizeof(float));
    float *v_buf = (float *)malloc((size_t)text_len * IH * sizeof(float));
    float *attn_out = (float *)malloc((size_t)text_len * IH * sizeof(float));
    float *ff_buf = (float *)malloc((size_t)text_len * FD * sizeof(float));
    float *h_buf = (float *)malloc(x_bytes);
    
    memcpy(tmp, emb, x_bytes);
    
    for (int l = 0; l < REFINER_LAYERS; l++) {
        /* norm1 */
        for (int t = 0; t < text_len; t++)
            rmsnorm_noweight(h_buf + (size_t)t * H, tmp + (size_t)t * H, H);
        
        /* QKV projection */
        for (int t = 0; t < text_len; t++) {
            linear_layer(q_buf + (size_t)t * IH, h_buf + (size_t)t * H, tc->ref_qkv[l], NULL, IH, H);
            linear_layer(k_buf + (size_t)t * IH, h_buf + (size_t)t * H, tc->ref_qkv[l] + (int64_t)IH * H, NULL, IH, H);
            linear_layer(v_buf + (size_t)t * IH, h_buf + (size_t)t * H, tc->ref_qkv[l] + (int64_t)2 * IH * H, NULL, IH, H);
        }
        
        /* QK norm (per-head RMSNorm, no weight) */
        for (int t = 0; t < text_len; t++) {
            for (int h = 0; h < HEADS; h++) {
                rmsnorm_noweight(q_buf + (size_t)t * IH + h * HDIM, q_buf + (size_t)t * IH + h * HDIM, HDIM);
                rmsnorm_noweight(k_buf + (size_t)t * IH + h * HDIM, k_buf + (size_t)t * IH + h * HDIM, HDIM);
            }
        }
        
        /* Causal self-attention */
        memset(attn_out, 0, (size_t)text_len * IH * sizeof(float));
        /* The score row is exactly text_len wide. It used to be `float scores[256]` with a
         * "max text_len" comment, which silently capped the usable prompt length and overran the
         * stack for anything longer -- a hardcoded model limit dressed up as an array. */
        float *scores = (float *)malloc((size_t)text_len * sizeof(float));
        if (!scores) return -1;
        for (int q = 0; q < text_len; q++) {
            for (int h = 0; h < HEADS; h++) {
                float *qq = q_buf + (size_t)q * IH + h * HDIM;
                /* softmax over keys 0..q */
                float max_score = -1e30f;
                for (int k = 0; k <= q; k++) {
                    float *kk = k_buf + (size_t)k * IH + h * HDIM;
                    scores[k] = 0.0f;
                    for (int d = 0; d < HDIM; d++) scores[k] += qq[d] * kk[d];
                    scores[k] /= sqrtf((float)HDIM);
                    if (scores[k] > max_score) max_score = scores[k];
                }
                float sum_exp = 0.0f;
                for (int k = 0; k <= q; k++) {
                    scores[k] = expf(scores[k] - max_score);
                    sum_exp += scores[k];
                }
                float *oo = attn_out + (size_t)q * IH + h * HDIM;
                for (int k = 0; k <= q; k++) {
                    float *vv = v_buf + (size_t)k * IH + h * HDIM;
                    float wgt = scores[k] / sum_exp;
                    for (int d = 0; d < HDIM; d++) oo[d] += wgt * vv[d];
                }
            }
        }
        free(scores); scores = NULL;
        
        /* Output projection */
        for (int t = 0; t < text_len; t++)
            linear_layer(tmp + (size_t)t * H, attn_out + (size_t)t * IH, tc->ref_out[l], NULL, H, IH);
        
        /* Residual */
        for (size_t i = 0; i < (size_t)text_len * H; i++) tmp[i] += emb[i];
        memcpy(emb, tmp, x_bytes);
        
        /* norm2 + FFN (SwiGLU) */
        memcpy(h_buf, tmp, x_bytes);
        for (int t = 0; t < text_len; t++)
            rmsnorm_noweight(tmp + (size_t)t * H, h_buf + (size_t)t * H, H);
        
        /* fc1: H -> 2*FD */
        for (int t = 0; t < text_len; t++)
            linear_layer(ff_buf + (size_t)t * FD, tmp + (size_t)t * H, tc->ref_fc1[l], NULL, FD, H);
        
        /* SwiGLU: first half SiLU, multiply by second half */
        for (int t = 0; t < text_len; t++) {
            float *ff = ff_buf + (size_t)t * FD;
            for (int i = 0; i < FD / 2; i++) {
                float gate = ff[i] / (1.0f + expf(-ff[i])); /* SiLU */
                ff[i] = gate * ff[i + FD / 2];
            }
        }
        
        /* fc2: FD/2 -> H */
        for (int t = 0; t < text_len; t++)
            linear_layer(tmp + (size_t)t * H, ff_buf + (size_t)t * FD, tc->ref_fc2[l], NULL, H, FD / 2);
        
        /* Residual */
        for (size_t i = 0; i < (size_t)text_len * H; i++) tmp[i] += emb[i];
        memcpy(emb, tmp, x_bytes);
    }
    
    /* Final norm */
    for (int t = 0; t < text_len; t++)
        rmsnorm_noweight(emb + (size_t)t * H, emb + (size_t)t * H, H);
    
    free(tmp); free(q_buf); free(k_buf); free(v_buf);
    free(attn_out); free(ff_buf); free(h_buf);
}
