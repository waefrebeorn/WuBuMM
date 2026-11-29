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
#define KOKORO_LN_EPS       1e-12f   /* ALBERT */
#define KOKORO_LN_EPS_ADALN 1e-5f    /* StyleTTS2 LayerNorm / AdaLayerNorm */
#define KOKORO_STYLE_DIM    128
#define KOKORO_MAX_DUR      50
#define KOKORO_LSTM_HID     256
#define KOKORO_DEN          512   /* bert_encoder out / predictor width */
#define KOKORO_TENC_CH      512   /* text encoder channels */
#define KOKORO_NSYM         178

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

/* ---- prosody predictor (kokoro/modules.py: DurationEncoder + ProsodyPredictor) ---- */

typedef struct {
    const float *w_ih, *w_hh, *b_ih, *b_hh;      /* forward direction */
    const float *w_ih_r, *w_hh_r, *b_ih_r, *b_hh_r;  /* reverse direction */
} kokoro_bilstm_t;

typedef struct {
    kokoro_bilstm_t lstm[3];                      /* DurationEncoder: 640 -> 512 each */
    const float *ada_fc_w[3], *ada_fc_b[3];       /* AdaLayerNorm fc: 128 -> 1024 */
    kokoro_bilstm_t dur_lstm;                     /* ProsodyPredictor.lstm: 640 -> 512 (duration path) */
    kokoro_bilstm_t shared;                       /* ProsodyPredictor.shared: 640 -> 512 (F0/N path) */
    const float *dur_w, *dur_b;                   /* duration_proj: 512 -> 50 */
} kokoro_dur_enc_t;

/* text encoder (embedding -> 3 x conv1d/LayerNorm/LeakyReLU -> BiLSTM) */
typedef struct {
    const float *w_v, *w_g, *bias, *gamma, *beta;   /* weight_norm pair + conv bias + LN affine */
} kokoro_conv_block_t;

void kokoro_text_encoder(const float *emb, const int *ids, int T,
                         const kokoro_conv_block_t *blk, int depth,
                         const kokoro_bilstm_t *lstm,
                         float *out, float *scratch);
int  kokoro_tenc_scratch(int T);
/* expand token features to frames; returns frame count (= sum durs) */
int  kokoro_align(const float *tenc, const int *durs, int T, int C, float *out, int *align);

/* F0 / N heads: AdaIN residual blocks, then a 1x1 conv to one channel */
typedef struct {
    int c_in, c_out, upsample;
    const float *w1_v, *w1_g, *b1, *w2_v, *w2_g, *b2;
    const float *n1_fc_w, *n1_fc_b, *n2_fc_w, *n2_fc_b;
    const float *wsc_v, *wsc_g;            /* 1x1 shortcut, NULL when c_in == c_out */
    const float *pool_v, *pool_g, *pool_b; /* depthwise ConvTranspose, NULL when not upsampling */
} kokoro_adain_blk_t;

typedef struct {
    kokoro_bilstm_t lstm;
    const kokoro_adain_blk_t *blocks;
    int nblk;
    const float *proj_w, *proj_b;
} kokoro_f0n_head_t;

int  kokoro_adain_scratch(int ci, int co, int T, int upsample);
void kokoro_adain_block(const kokoro_adain_blk_t *b, const float *xin, int T,
                        const float *style, float *xout, float *scratch);
void kokoro_f0n_head(const kokoro_f0n_head_t *h, const float *en, int F,
                     const float *style, float *out, float *scratch);
int  kokoro_f0n_scratch(int F);

/* decoder head (everything before the Generator) - conv layout [C,T] */
int  kokoro_dec_hdr_scratch(int F, int nblk);
void kokoro_decoder_head(const float *asr, int F, const float *f0c, const float *nc,
                         const float *style,
                         const kokoro_adain_blk_t *enc,
                         const kokoro_adain_blk_t *dec, int nblk,
                         const float *ar_w, const float *ar_g, const float *ar_b,
                         float *out, float *scratch);

#define KOKORO_NFFT 20
#define KOKORO_HOP  5

typedef struct {
    int ci, co, k, stride, pad;
    int transposed;              /* ConvTranspose1d weights are [in, out, K], not [out, in, K] */
    const float *w_v, *w_g, *b;
} kokoro_convspec_t;

typedef struct {
    int c;
    int k[3], dil[3];
    const float *c1_v[3], *c1_g[3], *c1_b[3];
    const float *c2_v[3], *c2_g[3], *c2_b[3];
    const float *n1_fc_w[3], *n1_fc_b[3];
    const float *n2_fc_w[3], *n2_fc_b[3];
    const float *alpha1[3], *alpha2[3];
} kokoro_resblk_t;

void kokoro_resblock(const kokoro_resblk_t *r, const float *xin, int T, const float *style,
                     float *out, float *scratch);
int  kokoro_istft(const float *spec, const float *phase, int bins, int nf, float *out);
int  kokoro_generator(const float *har, int nf, const float *x0, int T0,
                      const kokoro_convspec_t *ups, const kokoro_resblk_t *res,
                      const kokoro_convspec_t *nconv, const kokoro_resblk_t *nres,
                      const kokoro_convspec_t *post, const float *style,
                      float *audio, float *scratch);

/* generator harmonic source + STFT */
void kokoro_sine_source(const float *f0_frames, int F, const float *lin_w, const float *lin_b,
                        float *out);
int  kokoro_stft(const float *x, int L, float *mag, float *phase);
int  kokoro_stft_frames(int L);

/* bert_encoder: Linear(768 -> 512) per token. out is [T,512]. */
void kokoro_bert_encoder(const float *bert, int T, const float *w, const float *b, float *out);

void kokoro_bilstm(const float *x, int T, int I, int H,
                   const float *wih, const float *whh, const float *bih, const float *bhh,
                   const float *wih_r, const float *whh_r, const float *bih_r, const float *bhh_r,
                   float *out, float *scratch);

void kokoro_ada_ln(float *x, int T, int C, const float *style, int D,
                   const float *fc_w, const float *fc_b, float *gb);

int  kokoro_dur_enc_scratch(int T);
void kokoro_duration_encoder(const kokoro_dur_enc_t *e, const float *x, const float *style,
                             int T, float *out, float *scratch);
void kokoro_predictor_dur(const kokoro_dur_enc_t *e, const float *d, int T,
                          float *lstm_out, float *logits, float *scratch);

#endif /* WUBUMM_KOKORO_H */
