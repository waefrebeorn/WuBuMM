/*
 * wubumm_depth_dec.c — Music3 RVQ Depth Decoder (4-layer transformer).
 *
 * Architecture: 4 layers of (RMSNorm → Causal Self-Attn → RMSNorm → SwiGLU FFN)
 * Plus: audio_embeddings, projection, pos_embedding, audio_heads
 *
 * Input:  [steps, hidden_size] embeddings (LLM hidden + code embeddings)
 * Output: [steps, hidden_size] hidden states
 */
#include "wubumm_depth_dec.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#define HIDDEN 4096
#define HEADS 16
#define HEAD_DIM 256  /* HIDDEN / HEADS */
#define FF 6144
#define LAYERS 4
#define MAX_AUDIO_VOCAB 1024
#define NUM_CODEBOOKS 8
#define MAX_POS 16

struct wubumm_depth_dec {
    /* Embeddings */
    float *audio_embeddings;  /* [MAX_AUDIO_VOCAB * (NUM_CODEBOOKS-1), HIDDEN] */
    float *proj_weight;       /* [HIDDEN, HIDDEN] */
    float *pos_embedding;     /* [MAX_POS, HIDDEN] */
    
    /* Layers */
    struct {
        float *ln1_weight, *ln2_weight;  /* [HIDDEN] */
        float *q_weight, *k_weight, *v_weight, *o_weight;  /* [HIDDEN, HIDDEN] */
        float *gate_weight, *up_weight;  /* [FF, HIDDEN] */
        float *down_weight;  /* [HIDDEN, FF] */
    } layers[LAYERS];
    
    float *norm_weight;  /* [HIDDEN] */
    float *audio_heads[NUM_CODEBOOKS - 1];  /* [MAX_AUDIO_VOCAB, HIDDEN] each */
};

/* ---- helpers ---- */

static void rmsnorm(const float *x, const float *w, float *y, int d) {
    double sum = 0;
    for (int i = 0; i < d; i++) sum += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(sum / d) + 1e-6f);
    for (int i = 0; i < d; i++) y[i] = x[i] * w[i] * inv;
}

static void linear(const float *x, const float *w, float *y, int in_d, int out_d) {
    for (int o = 0; o < out_d; o++) {
        double sum = 0;
        for (int i = 0; i < in_d; i++) sum += (double)w[o * in_d + i] * x[i];
        y[o] = (float)sum;
    }
}

static void linear_batch(const float *x, const float *w, float *y, int in_d, int out_d, int batch) {
    /* AVX2-optimized linear layer: y = x * W^T */
    /* W is [out_d, in_d] row-major, x is [batch, in_d], y is [batch, out_d] */
    #ifdef __AVX2__
    for (int b = 0; b < batch; b++) {
        const float *xb = x + b * in_d;
        float *yb = y + b * out_d;
        for (int o = 0; o < out_d; o++) {
            const float *w_row = w + o * in_d;
            __m256 acc = _mm256_setzero_ps();
            int i = 0;
            for (; i + 8 <= in_d; i += 8) {
                __m256 xv = _mm256_loadu_ps(xb + i);
                __m256 wv = _mm256_loadu_ps(w_row + i);
                acc = _mm256_fmadd_ps(xv, wv, acc);
            }
            /* Horizontal sum */
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 s = _mm_add_ps(lo, hi);
            s = _mm_hadd_ps(s, s);
            s = _mm_hadd_ps(s, s);
            float sum = _mm_cvtss_f32(s);
            for (; i < in_d; i++) sum += w_row[i] * xb[i];
            yb[o] = sum;
        }
    }
    #else
    for (int b = 0; b < batch; b++) {
        const float *xb = x + b * in_d;
        float *yb = y + b * out_d;
        for (int o = 0; o < out_d; o++) {
            double sum = 0;
            for (int i = 0; i < in_d; i++) sum += (double)w[o * in_d + i] * xb[i];
            yb[o] = (float)sum;
        }
    }
    #endif
}

/* Causal self-attention for a single batch element */
static void causal_attn(const float *Q, const float *K, const float *V, float *O,
                         int seq_len, int heads, int head_dim) {
    /* Q, K, V: [seq_len, heads*head_dim] */
    /* O: [seq_len, heads*head_dim] */
    int d = heads * head_dim;
    float scale = 1.0f / sqrtf((float)head_dim);
    float *scores = malloc((size_t)seq_len * sizeof(float));
    
    for (int h = 0; h < heads; h++) {
        for (int qi = 0; qi < seq_len; qi++) {
            float *out = O + qi * d + h * head_dim;
            /* Compute attention scores */
            /* scores: seq_len floats, allocated once above */
            float max_score = -1e9f;
            for (int ki = 0; ki <= qi; ki++) {
                float dot = 0;
                #ifdef __AVX2__
                __m256 acc = _mm256_setzero_ps();
                int j = 0;
                for (; j + 8 <= head_dim; j += 8) {
                    __m256 qv = _mm256_loadu_ps(Q + qi * d + h * head_dim + j);
                    __m256 kv = _mm256_loadu_ps(K + ki * d + h * head_dim + j);
                    acc = _mm256_fmadd_ps(qv, kv, acc);
                }
                __m128 lo = _mm256_castps256_ps128(acc);
                __m128 hi = _mm256_extractf128_ps(acc, 1);
                __m128 s = _mm_add_ps(lo, hi);
                s = _mm_hadd_ps(s, s);
                s = _mm_hadd_ps(s, s);
                dot = _mm_cvtss_f32(s);
                for (; j < head_dim; j++)
                    dot += Q[qi * d + h * head_dim + j] * K[ki * d + h * head_dim + j];
                #else
                for (int j = 0; j < head_dim; j++) {
                    dot += Q[qi * d + h * head_dim + j] * K[ki * d + h * head_dim + j];
                }
                #endif
                scores[ki] = dot * scale;
                if (scores[ki] > max_score) max_score = scores[ki];
            }
            /* Softmax */
            float sum = 0;
            for (int ki = 0; ki <= qi; ki++) {
                scores[ki] = expf(scores[ki] - max_score);
                sum += scores[ki];
            }
            float inv_sum = 1.0f / sum;
            /* Weighted sum of values */
            for (int j = 0; j < head_dim; j++) out[j] = 0;
            for (int ki = 0; ki <= qi; ki++) {
                float w = scores[ki] * inv_sum;
                #ifdef __AVX2__
                __m256 wv = _mm256_set1_ps(w);
                int j = 0;
                for (; j + 8 <= head_dim; j += 8) {
                    __m256 vv = _mm256_loadu_ps(V + ki * d + h * head_dim + j);
                    __m256 ov = _mm256_loadu_ps(out + j);
                    ov = _mm256_fmadd_ps(wv, vv, ov);
                    _mm256_storeu_ps(out + j, ov);
                }
                for (; j < head_dim; j++) out[j] += w * V[ki * d + h * head_dim + j];
                #else
                for (int j = 0; j < head_dim; j++) {
                    out[j] += w * V[ki * d + h * head_dim + j];
                }
                #endif
            }
        }
    }
    free(scores);
}

/* ---- API ---- */

wubumm_depth_dec_t *wubumm_depth_dec_create(const char *weight_dir) {
    wubumm_depth_dec_t *dec = (wubumm_depth_dec_t*)calloc(1, sizeof(wubumm_depth_dec_t));
    if (!dec) return NULL;
    
    char path[1024];
    FILE *f;
    
    #define LOAD(name, ptr, n) do { \
        snprintf(path, sizeof(path), "%s/" name ".bin", weight_dir); \
        f = fopen(path, "rb"); if (!f) { fprintf(stderr, "FAIL: %s\n", path); free(dec); return NULL; } \
        ptr = (float*)malloc((n) * sizeof(float)); \
        fread(ptr, sizeof(float), (n), f); fclose(f); \
    } while(0)
    
    LOAD("audio_embeddings_weight", dec->audio_embeddings, MAX_AUDIO_VOCAB * (NUM_CODEBOOKS - 1) * HIDDEN);
    LOAD("projection_weight", dec->proj_weight, HIDDEN * HIDDEN);
    LOAD("pos_embedding_weight", dec->pos_embedding, MAX_POS * HIDDEN);
    
    for (int l = 0; l < LAYERS; l++) {
        char p[128];
        float *ptr;
        
        snprintf(p, sizeof(p), "layers_%d_input_layernorm_weight", l);
        snprintf(path, sizeof(path), "%s/%s.bin", weight_dir, p);
        f = fopen(path, "rb"); if (!f) { fprintf(stderr, "FAIL: %s\n", path); free(dec); return NULL; }
        ptr = (float*)malloc(HIDDEN * sizeof(float)); fread(ptr, sizeof(float), HIDDEN, f); fclose(f);
        dec->layers[l].ln1_weight = ptr;
        
        snprintf(p, sizeof(p), "layers_%d_post_attention_layernorm_weight", l);
        snprintf(path, sizeof(path), "%s/%s.bin", weight_dir, p);
        f = fopen(path, "rb"); if (!f) { fprintf(stderr, "FAIL: %s\n", path); free(dec); return NULL; }
        ptr = (float*)malloc(HIDDEN * sizeof(float)); fread(ptr, sizeof(float), HIDDEN, f); fclose(f);
        dec->layers[l].ln2_weight = ptr;
        
        snprintf(p, sizeof(p), "layers_%d_attn_to_q_weight", l);
        snprintf(path, sizeof(path), "%s/%s.bin", weight_dir, p);
        f = fopen(path, "rb"); if (!f) { fprintf(stderr, "FAIL: %s\n", path); free(dec); return NULL; }
        ptr = (float*)malloc(HIDDEN * HIDDEN * sizeof(float)); fread(ptr, sizeof(float), HIDDEN * HIDDEN, f); fclose(f);
        dec->layers[l].q_weight = ptr;
        
        snprintf(p, sizeof(p), "layers_%d_attn_to_k_weight", l);
        snprintf(path, sizeof(path), "%s/%s.bin", weight_dir, p);
        f = fopen(path, "rb"); if (!f) { fprintf(stderr, "FAIL: %s\n", path); free(dec); return NULL; }
        ptr = (float*)malloc(HIDDEN * HIDDEN * sizeof(float)); fread(ptr, sizeof(float), HIDDEN * HIDDEN, f); fclose(f);
        dec->layers[l].k_weight = ptr;
        
        snprintf(p, sizeof(p), "layers_%d_attn_to_v_weight", l);
        snprintf(path, sizeof(path), "%s/%s.bin", weight_dir, p);
        f = fopen(path, "rb"); if (!f) { fprintf(stderr, "FAIL: %s\n", path); free(dec); return NULL; }
        ptr = (float*)malloc(HIDDEN * HIDDEN * sizeof(float)); fread(ptr, sizeof(float), HIDDEN * HIDDEN, f); fclose(f);
        dec->layers[l].v_weight = ptr;
        
        snprintf(p, sizeof(p), "layers_%d_attn_to_out_weight", l);
        snprintf(path, sizeof(path), "%s/%s.bin", weight_dir, p);
        f = fopen(path, "rb"); if (!f) { fprintf(stderr, "FAIL: %s\n", path); free(dec); return NULL; }
        ptr = (float*)malloc(HIDDEN * HIDDEN * sizeof(float)); fread(ptr, sizeof(float), HIDDEN * HIDDEN, f); fclose(f);
        dec->layers[l].o_weight = ptr;
        
        snprintf(p, sizeof(p), "layers_%d_gate_proj_weight", l);
        snprintf(path, sizeof(path), "%s/%s.bin", weight_dir, p);
        f = fopen(path, "rb"); if (!f) { fprintf(stderr, "FAIL: %s\n", path); free(dec); return NULL; }
        ptr = (float*)malloc(FF * HIDDEN * sizeof(float)); fread(ptr, sizeof(float), FF * HIDDEN, f); fclose(f);
        dec->layers[l].gate_weight = ptr;
        
        snprintf(p, sizeof(p), "layers_%d_up_proj_weight", l);
        snprintf(path, sizeof(path), "%s/%s.bin", weight_dir, p);
        f = fopen(path, "rb"); if (!f) { fprintf(stderr, "FAIL: %s\n", path); free(dec); return NULL; }
        ptr = (float*)malloc(FF * HIDDEN * sizeof(float)); fread(ptr, sizeof(float), FF * HIDDEN, f); fclose(f);
        dec->layers[l].up_weight = ptr;
        
        snprintf(p, sizeof(p), "layers_%d_down_proj_weight", l);
        snprintf(path, sizeof(path), "%s/%s.bin", weight_dir, p);
        f = fopen(path, "rb"); if (!f) { fprintf(stderr, "FAIL: %s\n", path); free(dec); return NULL; }
        ptr = (float*)malloc(HIDDEN * FF * sizeof(float)); fread(ptr, sizeof(float), HIDDEN * FF, f); fclose(f);
        dec->layers[l].down_weight = ptr;
    }
    
    LOAD("norm_weight", dec->norm_weight, HIDDEN);
    
    for (int i = 0; i < NUM_CODEBOOKS - 1; i++) {
        char name[64];
        float *ptr;
        snprintf(name, sizeof(name), "audio_heads_%d_weight", i);
        snprintf(path, sizeof(path), "%s/%s.bin", weight_dir, name);
        f = fopen(path, "rb"); if (!f) { fprintf(stderr, "FAIL: %s\n", path); free(dec); return NULL; }
        ptr = (float*)malloc(MAX_AUDIO_VOCAB * HIDDEN * sizeof(float)); fread(ptr, sizeof(float), MAX_AUDIO_VOCAB * HIDDEN, f); fclose(f);
        dec->audio_heads[i] = ptr;
    }
    
    #undef LOAD
    return dec;
}

void wubumm_depth_dec_destroy(wubumm_depth_dec_t *dec) {
    if (!dec) return;
    free(dec->audio_embeddings);
    free(dec->proj_weight);
    free(dec->pos_embedding);
    for (int l = 0; l < LAYERS; l++) {
        free(dec->layers[l].ln1_weight);
        free(dec->layers[l].ln2_weight);
        free(dec->layers[l].q_weight);
        free(dec->layers[l].k_weight);
        free(dec->layers[l].v_weight);
        free(dec->layers[l].o_weight);
        free(dec->layers[l].gate_weight);
        free(dec->layers[l].up_weight);
        free(dec->layers[l].down_weight);
    }
    free(dec->norm_weight);
    for (int i = 0; i < NUM_CODEBOOKS - 1; i++) free(dec->audio_heads[i]);
    free(dec);
}

/* Forward pass: compute hidden states for input embeddings */
void wubumm_depth_dec_forward(wubumm_depth_dec_t *dec, const float *inputs, float *output,
                               int seq_len) {
    /* inputs: [seq_len, HIDDEN] */
    /* Add position embeddings */
    float *hidden = (float*)malloc(seq_len * HIDDEN * sizeof(float));
    for (int t = 0; t < seq_len; t++) {
        for (int d = 0; d < HIDDEN; d++) {
            hidden[t * HIDDEN + d] = inputs[t * HIDDEN + d] + dec->pos_embedding[t * HIDDEN + d];
        }
    }
    
    /* Temporary buffers — sized for max dimension (FF > HIDDEN) */
    float *tmp1 = (float*)malloc(seq_len * HIDDEN * sizeof(float));
    float *tmp2 = (float*)malloc(seq_len * FF * sizeof(float));  /* FF > HIDDEN */
    float *q_buf = (float*)malloc(seq_len * HIDDEN * sizeof(float));
    float *k_buf = (float*)malloc(seq_len * HIDDEN * sizeof(float));
    float *v_buf = (float*)malloc(seq_len * HIDDEN * sizeof(float));
    float *attn_out = (float*)malloc(seq_len * HIDDEN * sizeof(float));
    float *ff_buf = (float*)malloc(seq_len * FF * sizeof(float));
    
    for (int l = 0; l < LAYERS; l++) {
        /* RMSNorm */
        for (int t = 0; t < seq_len; t++)
            rmsnorm(hidden + t * HIDDEN, dec->layers[l].ln1_weight, tmp1 + t * HIDDEN, HIDDEN);
        
        /* Q, K, V projections */
        linear_batch(tmp1, dec->layers[l].q_weight, q_buf, HIDDEN, HIDDEN, seq_len);
        linear_batch(tmp1, dec->layers[l].k_weight, k_buf, HIDDEN, HIDDEN, seq_len);
        linear_batch(tmp1, dec->layers[l].v_weight, v_buf, HIDDEN, HIDDEN, seq_len);
        
        /* Causal attention */
        causal_attn(q_buf, k_buf, v_buf, attn_out, seq_len, HEADS, HEAD_DIM);
        
        /* Output projection */
        linear_batch(attn_out, dec->layers[l].o_weight, tmp2, HIDDEN, HIDDEN, seq_len);
        
        /* Residual */
        for (int i = 0; i < seq_len * HIDDEN; i++) hidden[i] += tmp2[i];
        
        /* FFN */
        for (int t = 0; t < seq_len; t++)
            rmsnorm(hidden + t * HIDDEN, dec->layers[l].ln2_weight, tmp1 + t * HIDDEN, HIDDEN);
        
        /* Gate + Up */
        linear_batch(tmp1, dec->layers[l].gate_weight, ff_buf, HIDDEN, FF, seq_len);
        linear_batch(tmp1, dec->layers[l].up_weight, tmp2, HIDDEN, FF, seq_len);
        
        /* SiLU(gate) * up */
        for (int i = 0; i < seq_len * FF; i++) {
            float g = ff_buf[i];
            ff_buf[i] = g / (1.0f + expf(-g)) * tmp2[i];
        }
        
        /* Down projection */
        linear_batch(ff_buf, dec->layers[l].down_weight, tmp2, FF, HIDDEN, seq_len);
        
        /* Residual */
        for (int i = 0; i < seq_len * HIDDEN; i++) hidden[i] += tmp2[i];
    }
    
    /* Final norm */
    for (int t = 0; t < seq_len; t++)
        rmsnorm(hidden + t * HIDDEN, dec->norm_weight, output + t * HIDDEN, HIDDEN);
    
    free(hidden); free(tmp1); free(tmp2);
    free(q_buf); free(k_buf); free(v_buf);
    free(attn_out); free(ff_buf);
}

/* Get logits for audio code prediction */
void wubumm_depth_dec_logits(wubumm_depth_dec_t *dec, const float *hidden, float *logits,
                              int codebook_idx) {
    /* hidden: [HIDDEN] (last step) */
    /* logits: [MAX_AUDIO_VOCAB] */
    linear(hidden, dec->audio_heads[codebook_idx], logits, HIDDEN, MAX_AUDIO_VOCAB);
}
