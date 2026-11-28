/*
 * wubumm_kokoro.h - WuBuMM engine: Kokoro-82M text-to-speech.
 *
 * Facts taken from the shipped checkpoint (tools/kokoro_export.py) rather than from ALBERT defaults:
 *   embeddings: word (178,128) + position (512,128) + token_type (2,128) -> LayerNorm(128)
 *   embedding_hidden_mapping_in: Linear(128 -> 768)
 *   encoder: ONE parameter-shared layer group, applied `num_hidden_layers` times (ALBERT ties them)
 *       attention: q/k/v/dense 768x768, post-norm LayerNorm(768), 12 heads x 64
 *       ffn: 768 -> 2048, gelu(exact erf), 2048 -> 768, post-norm LayerNorm(768)
 *   output: last_hidden_state [T, 768] (the pooler is unused by Kokoro's path)
 *
 * ALBERT specifics that are easy to get wrong and silent when wrong:
 *   - LayerNorm eps is 1e-12 (BERT-family), not the 1e-5 used elsewhere in this engine
 *   - activation is exact gelu (erf), NOT the tanh approximation
 *   - the layer group is shared: after the first, the same weights run 11 more times
 */
#ifndef WUBUMM_KOKORO_H
#define WUBUMM_KOKORO_H

#include <stdint.h>

#define KOKORO_N_TOKEN      178
#define KOKORO_EMB_DIM      128
#define KOKORO_HIDDEN       768
#define KOKORO_FFN          2048
#define KOKORO_HEADS        12
#define KOKORO_HEAD_DIM     64      /* 768 / 12 */
#define KOKORO_LAYERS       12
#define KOKORO_MAX_POS      512
#define KOKORO_LN_EPS       1e-12f

/* Weight pointers for one ALBERT layer group (shared across all LAYERS applications). */
typedef struct {
    const float *q_w, *q_b;     /* [768,768] [768] */
    const float *k_w, *k_b;
    const float *v_w, *v_b;
    const float *o_w, *o_b;     /* attention.dense */
    const float *attn_ln_w, *attn_ln_b;   /* post-attention LayerNorm */
    const float *ffn_w, *ffn_b;           /* [2048,768] [2048] */
    const float *ffn_out_w, *ffn_out_b;   /* [768,2048] [768] */
    const float *out_ln_w, *out_ln_b;     /* full_layer_layer_norm */
} kokoro_albert_layer_t;

typedef struct {
    const float *word_emb;        /* [178,128] */
    const float *pos_emb;         /* [512,128] */
    const float *tok_emb;         /* [2,128]   (always index 0 here) */
    const float *emb_ln_w, *emb_ln_b;     /* [128] */
    const float *proj_w, *proj_b;         /* [768,128] [768] */
    kokoro_albert_layer_t layer;          /* the single shared group */
} kokoro_albert_t;

/* LayerNorm over a contiguous vector, in place (eps = KOKORO_LN_EPS caller-side). */
void kokoro_ln(float *x, const float *w, const float *b, int d, float eps);

/* Exact gelu: 0.5x(1 + erf(x/sqrt(2))). Not the tanh approximation. */
float kokoro_gelu(float x);

/* out[n] = sum_k x[k]*w[n*K+k] + b[n]   (w row-major [N,K]) */
void kokoro_linear(const float *x, const float *w, const float *b, float *out, int K, int N);

/* Run the ALBERT text encoder.
 *   ids : [T] token ids (already including the leading/trailing 0 pads)
 *   out : [T*768] token-major (row t is token t) - matches the reference dump transposed.
 * scratch must hold at least 768*T + 2048 floats; see kokoro_albert_scratch().
 * Returns 0 on success. */
int kokoro_albert_forward(const kokoro_albert_t *m, const int32_t *ids, int T,
                          float *out, float *scratch);

/* Floats of scratch kokoro_albert_forward needs for T tokens. */
int kokoro_albert_scratch(int T);

#endif /* WUBUMM_KOKORO_H */
