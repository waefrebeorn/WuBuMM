/* wubumm_h3_engine.c — Full H3 denoising engine with text conditioning
 * Loads INT8 quantized weights from build/h3_q8_weights/
 * Accepts pre-conditioned text embeddings
 * Runs flow matching denoising loop
 * Outputs video latents for VAE decode
 *
 * Build: cl /O2 /std:c11 /Fe:build\wubumm_h3_engine.exe src\wubumm_h3_engine.c src\wubumm_h3block_q8.c /link /out:build\wubumm_h3_engine.exe
 */
#include <stdio.h>

#define NLE "\n"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdint.h>
#include <time.h>

#include "wubumm_h3_rope.h"
#include "wubumm_h3_convrot.h"
#include "wubumm_h3_time.h"

#define H3_HIDDEN     5376
#define H3_HEADS      56
#define H3_HEAD_DIM   128
#define H3_INNER      (H3_HEADS * H3_HEAD_DIM)  /* 7168 */
#define H3_FFN        14336
#define H3_LAYERS     50
#define H3_TE_DIM     8
#define H3_ROPE_DIM   96  /* 2 * 3 * 16 */
#define H3_VIDEO_PATCH 96  /* 24 * 1 * 2 * 2 */
#define H3_VIDEO_PATCH_T 1
#define H3_VIDEO_PATCH_H 2
#define H3_VIDEO_PATCH_W 2
#define H3_LATENT_CH  24
#define H3_TEXT_DIM   5120  /* text encoder width; condition_proj maps it to hidden */
#define H3_TEXT_DIM   5120

/* H3 block weights (INT8 + scales) */
typedef struct {
    const int8_t *q_q, *q_k, *q_v, *q_out;
    const int8_t *q_ff1, *q_ffg, *q_ff2;
    const float *rs_q, *rs_k, *rs_v, *rs_out;
    const float *rs_ff1, *rs_ffg, *rs_ff2;
    const float *nq_w, *nk_w;
    const float *ada_w, *ada_b;
    const float *norm1_w, *norm2_w;
} h3_block_t;

static h3_block_t blocks[H3_LAYERS];
static int initialized = 0;
static char weights_dir[1024] = "build/h3_q8_weights";
/* Set by <weights_dir>/convrot: 1 means the weights were Hadamard-rotated before rounding, so
 * every GEMM input has to be rotated the same way. H is orthonormal, so the pairing leaves the
 * dot product unchanged and only the *quantiser* sees a friendlier distribution. */
static int convrot_on = 0;

/* Final layer */
static float *final_norm_w;
static float *final_video_w, *final_video_b;
static float *audio_patch_w, *audio_patch_b, *final_audio_w, *final_audio_b;   /* audio_latents_dim = 32 */
/* Latent round trip: rows96 -> hidden (video_patch_proj) and the AdaLN timestep curve. */
static float *video_patch_w, *video_patch_b, *adaln_table;
/* The final layer has its own AdaLN (expand_ratio=2, modality_count=1): shift, then scale. */
static float *final_adaln_w, *final_adaln_b;
#define H3_ADALN_GRID 1025

/* INT8 GEMV: y = W_int8 * x_fp32 * scale */
static void gemv_i8(const int8_t *w, const float *row_scales, const float *x,
                    float *y, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        double acc = 0;
        const int8_t *wr = w + (size_t)r * cols;
        for (int c = 0; c < cols; c++) acc += (double)wr[c] * x[c];
        y[r] = (float)acc * row_scales[r];
    }
}

/* INT8 GEMM: Y = W_int8 * X_fp32 * scale */
static void gemm_i8(const int8_t *w, const float *row_scales, const float *x,
                    float *y, int M, int N, int K) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double acc = 0;
            for (int k = 0; k < K; k++) acc += (double)x[m * K + k] * w[n * K + k];
            y[m * N + n] = (float)acc * row_scales[n];
        }
    }
}

static void *load_file(const char *name, size_t expected) {
    char path[2048];
    snprintf(path, 2048, "%s/%s", weights_dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); return NULL; }
    void *buf = malloc(expected);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, expected, f);
    fclose(f);
    if ((size_t)n != expected) { fprintf(stderr, "SHORT READ: %s (%zu/%zu)\n", path, n, expected); free(buf); return NULL; }
    return buf;
}

static int load_block(int bl) {
    char name[256];
    h3_block_t *b = &blocks[bl];
    size_t wq_n = (size_t)H3_INNER * H3_HIDDEN;
    size_t wo_n = (size_t)H3_HIDDEN * H3_INNER;
    size_t wf_n = (size_t)H3_FFN * H3_HIDDEN;
    size_t wf2_n = (size_t)H3_HIDDEN * H3_FFN;

    #define LOAD(buf, fmt, sz) { snprintf(name, 256, fmt, bl); buf = load_file(name, sz); if(!buf) return -1; }
    LOAD(b->q_q, "block_%d_q.i8", wq_n);
    LOAD(b->q_k, "block_%d_k.i8", wq_n);
    LOAD(b->q_v, "block_%d_v.i8", wq_n);
    LOAD(b->q_out, "block_%d_out.i8", wo_n);
    LOAD(b->q_ff1, "block_%d_ff1.i8", wf_n);
    LOAD(b->q_ffg, "block_%d_ffg.i8", wf_n);
    LOAD(b->q_ff2, "block_%d_ff2.i8", wf2_n);
    LOAD(b->rs_q, "block_%d_q.scale", H3_INNER * sizeof(float));
    LOAD(b->rs_k, "block_%d_k.scale", H3_INNER * sizeof(float));
    LOAD(b->rs_v, "block_%d_v.scale", H3_INNER * sizeof(float));
    LOAD(b->rs_out, "block_%d_out.scale", H3_HIDDEN * sizeof(float));
    LOAD(b->rs_ff1, "block_%d_ff1.scale", H3_FFN * sizeof(float));
    LOAD(b->rs_ffg, "block_%d_ffg.scale", H3_FFN * sizeof(float));
    LOAD(b->rs_ff2, "block_%d_ff2.scale", H3_HIDDEN * sizeof(float));
    LOAD(b->nq_w, "block_%d_nq_w.f32", H3_HEAD_DIM * sizeof(float));
    LOAD(b->nk_w, "block_%d_nk_w.f32", H3_HEAD_DIM * sizeof(float));
    LOAD(b->ada_w, "block_%d_adaln_w.f32", 6 * 3 * H3_HIDDEN * H3_TE_DIM * sizeof(float));
    LOAD(b->ada_b, "block_%d_adaln_b.f32", 6 * 3 * H3_HIDDEN * sizeof(float));
    LOAD(b->norm1_w, "block_%d_norm1_w.f32", H3_HIDDEN * sizeof(float));
    LOAD(b->norm2_w, "block_%d_norm2_w.f32", H3_HIDDEN * sizeof(float));
    #undef LOAD
    return 0;
}

static void rmsnorm(float *x, const float *w, int n) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float r = (float)(1.0 / sqrt(ss / n + 1e-5));
    for (int i = 0; i < n; i++) x[i] *= r * w[i];
}

static inline float silu(float x) { return x / (1.0f + expf(-x)); }

/* Forward one H3 block */
/* ---- block forward, batched over the token dimension ------------------------------------------
 *
 * This used to call scalar gemv_i8 once per token per matrix: measured 311.8 s for one step at 21
 * tokens, which extrapolates to ~21 h for a 5070-token take. gemm_int8_f32_batched (AVX2 FMA,
 * OpenMP over weight rows, per-row scales, C[s*M + r] token-major) was already in the tree and
 * unused. Same arithmetic, different loop order -- the whole point of a batched GEMM is that the
 * weight row is decoded once for all tokens instead of once per token.
 *
 * Also fixed here, both against reference/ComfyUI-RH-MiniMax-H3:
 *   - attention is FULL, not causal: MiniMaxH3DiTBlock.forward calls varlen SDPA with cu_seqlens and
 *     no causal flag, so every token sees every token in the sequence.
 *   - the score buffer is bounded by a query block (ncnn uses the same 1024-row cap), so a 12.5k
 *     token take does not try to allocate seq^2 per head.
 */
#define H3_QBLK 128

/* Defined further down (the conditioning stage section); forward_block and h3_init use them. */
static void attention_full(const float *q, const float *k, const float *v, float *out, int n,
                           int IH, int HD, int heads, int qpkv);
static void attention_scalar(const float *q, const float *k, const float *v, float *out, int n,
                             int IH, int HD, int heads, int qpkv);
static int refiner_init(void);

static float *sbuf;            /* [n][H + 3IH + IH + H + 2FD] */
static size_t sbuf_cap;
static float *scores;          /* [H3_QBLK][n] */
static size_t scores_cap;

static int ensure_scratch(int n)
{
    const size_t per_token = (size_t)H3_HIDDEN + 3u * H3_INNER + H3_INNER + H3_HIDDEN +
                             2u * H3_FFN;
    const size_t need = (size_t)n * per_token;
    if (need > sbuf_cap) {
        free(sbuf);
        sbuf = (float *)malloc(need * sizeof(float));
        if (!sbuf) { sbuf_cap = 0; return -1; }
        sbuf_cap = need;
    }
    const size_t need_scores = (size_t)H3_QBLK * (size_t)n;
    if (need_scores > scores_cap) {
        free(scores);
        scores = (float *)malloc(need_scores * sizeof(float));
        if (!scores) { scores_cap = 0; return -1; }
        scores_cap = need_scores;
    }
    return 0;
}

/* ConvRot applies to one activation row at a time (it is a 256-group Hadamard along K). */
static void rotate_rows(float *buf, int n, int k)
{
    for (int s = 0; s < n; s++) wubumm_h3_convrot_rotate(buf + (size_t)s * k, (size_t)k);
}

extern void gemm_int8_f32_batched(const int8_t *B, const float *scale_b, const float *A, float *C,
                                  int M, int K, int N);

static void dbg_rms(const char *tag, const float *buf, size_t n)
{
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double)buf[i] * buf[i];
    printf("  [fwd] %-6s rms %.6f\n", tag, sqrt(ss / (double)n));
    fflush(stdout);
}

static void forward_block(h3_block_t *b, float *x, int seq,
                          const float *temb, const int *adaln_idx,
                          const float *rot_cos, const float *rot_sin)
{
    const int H = H3_HIDDEN, IH = H3_INNER, HD = H3_HEAD_DIM, FD = H3_FFN;
    const int heads = H3_HEADS;

    /* AdaLN: project the timestep curve vector -> 6 * MOD * H params (see h3_time.h for why there is
     * no silu here: the curve table already contains it). */
    static float adaln[6 * 3 * H3_HIDDEN];
    for (int i = 0; i < 6 * 3 * H; i++) {
        double acc = b->ada_b[i];
        const float *wrow = b->ada_w + (size_t)i * H3_TE_DIM;
        for (int j = 0; j < H3_TE_DIM; j++) acc += wrow[j] * temb[j];
        adaln[i] = (float)acc;
    }

    if (ensure_scratch(seq) != 0) { fprintf(stderr, "OOM: block scratch for %d tokens\n", seq); abort(); }
    float *xn = sbuf;
    float *q = xn + (size_t)seq * H;
    float *k = q + (size_t)seq * IH;
    float *v = k + (size_t)seq * IH;
    float *attn = v + (size_t)seq * IH;
    float *y = attn + (size_t)seq * IH;
    float *gu = y + (size_t)seq * H;

    const int fdbg = getenv("H3_FWD_DEBUG") != NULL;
#define FDBG(tag, buf, n) do { if (fdbg) dbg_rms(tag, buf, (size_t)(n)); } while (0)

    /* 1. AdaLN on the attention branch: xn = RMSNorm(x) * (1 + scale) + shift */
    for (int s = 0; s < seq; s++) {
        const float *smsa = adaln + (size_t)adaln_idx[s] * 6 * H;
        const float *xi = x + (size_t)s * H;
        float *xo = xn + (size_t)s * H;
        double ss = 0.0;
        for (int i = 0; i < H; i++) ss += (double)xi[i] * xi[i];
        const float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
        /* norm1 is a learned RMSNorm: the reference modulates `self.norm1(h)`, so the weight is part
         * of the value being scaled. Dropping it (the old code) changed x1's rms by 12%. */
        for (int i = 0; i < H; i++)
            xo[i] = xi[i] * inv * b->norm1_w[i] * (1.0f + smsa[H + i]) + smsa[i];
    }
    if (convrot_on) rotate_rows(xn, seq, H);
    FDBG("x1", xn, (size_t)seq * H);

    /* 2. QKV: one batched GEMM per projection. */
    gemm_int8_f32_batched(b->q_q, b->rs_q, xn, q, IH, H, seq);
    gemm_int8_f32_batched(b->q_k, b->rs_k, xn, k, IH, H, seq);
    gemm_int8_f32_batched(b->q_v, b->rs_v, xn, v, IH, H, seq);
    FDBG("q", q, (size_t)seq * IH);

    /* 3. Per-head QK RMSNorm + split-half RoPE. */
    for (int s = 0; s < seq; s++) {
        for (int h = 0; h < heads; h++) {
            float *qr = q + (size_t)s * IH + (size_t)h * HD;
            float *kr = k + (size_t)s * IH + (size_t)h * HD;
            double qss = 0.0, kss = 0.0;
            for (int d = 0; d < HD; d++) { qss += (double)qr[d] * qr[d]; kss += (double)kr[d] * kr[d]; }
            const float qinv = (float)(1.0 / sqrt(qss / HD + 1e-5));
            const float kinv = (float)(1.0 / sqrt(kss / HD + 1e-5));
            for (int d = 0; d < HD; d++) {
                qr[d] = qr[d] * qinv * b->nq_w[d];
                kr[d] = kr[d] * kinv * b->nk_w[d];
            }
            /* PARTIAL rotary, half-split over the FIRST 96 dims. This used to rotate HD/2 = 64 pairs
             * across the full 128-dim head, i.e. it rotated dims 96..127 (which must pass through) and
             * paired d with d+64 instead of d+48. Both are invisible when the rope is forced to identity,
             * which is exactly why the isolated 8-token gate read 0.99998 while the real sequence read
             * 0.99276. Reference: rotary_dim = 6 * rope_inv_freq_len = 96, _rotate_half on that slice
             * pairs d with d+48 (attention.py:_rotate_half, chunk(-1, 2) -> cat(-x2, x1)). */
            for (int d = 0; d < H3_ROPE_DIM / 2; d++) {
                const float cr = rot_cos[s * H3_ROPE_DIM + d];
                const float sn = rot_sin[s * H3_ROPE_DIM + d];
                const float q0 = qr[d], q1 = qr[d + H3_ROPE_DIM / 2];
                qr[d] = q0 * cr - q1 * sn;
                qr[d + H3_ROPE_DIM / 2] = q0 * sn + q1 * cr;
                const float k0 = kr[d], k1 = kr[d + H3_ROPE_DIM / 2];
                kr[d] = k0 * cr - k1 * sn;
                kr[d + H3_ROPE_DIM / 2] = k0 * sn + k1 * cr;
            }
        }
    }

    /* 4. Full attention, bounded query blocks (shared with the refiner: one implementation,
     *    so the two paths cannot drift apart). */
    /* No GQA: qkv_proj is exactly 3 * inner (21504 = 3 * 7168) and the reference views key and
     * value with the same num_heads as query, so every q head owns its own k/v head. Passing
     * heads/8 here (the old value) made every query head read one of only 8 key heads: the model's
     * attention was wrong for every token of every take. */
    attention_full(q, k, v, attn, seq, IH, HD, heads, 1);
    FDBG("attn", attn, (size_t)seq * IH);

    /* 5. Output projection + gated residual: x += gate_msa * out_proj(attn) */
    if (convrot_on) rotate_rows(attn, seq, IH);
    gemm_int8_f32_batched(b->q_out, b->rs_out, attn, y, H, IH, seq);
    for (int s = 0; s < seq; s++) {
        /* per-channel gate, not a scalar: _modulate_gate does `other.mul_(gate[row]).add_(x)`, and
         * gate[row] is a [hidden] vector. Reading adaln[2H] alone (a scalar) threw away all but one
         * channel of the gate -- measured as x_attn rms 1.14 vs the reference's 6.37. */
        const float *gate = adaln + (size_t)adaln_idx[s] * 6 * H + 2 * H;
        float *xi = x + (size_t)s * H;
        const float *yi = y + (size_t)s * H;
        for (int i = 0; i < H; i++) xi[i] += gate[i] * yi[i];
    }
    FDBG("x_attn", x, (size_t)seq * H);
    FDBG("y_out", y, (size_t)seq * H);

    /* 6. MLP branch: AdaLN(norm2) -> fc1 (gate, up) -> silu(gate)*up -> fc2 -> gated residual */
    for (int s = 0; s < seq; s++) {
        const float *smlp = adaln + (size_t)adaln_idx[s] * 6 * H + 3 * H;
        const float *xi = x + (size_t)s * H;
        float *xo = xn + (size_t)s * H;
        double ss = 0.0;
        for (int i = 0; i < H; i++) ss += (double)xi[i] * xi[i];
        const float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
        for (int i = 0; i < H; i++)
            xo[i] = xi[i] * inv * b->norm2_w[i] * (1.0f + smlp[H + i]) + smlp[i];
    }
    if (convrot_on) rotate_rows(xn, seq, H);
    gemm_int8_f32_batched(b->q_ff1, b->rs_ff1, xn, gu, FD, H, seq);
    gemm_int8_f32_batched(b->q_ffg, b->rs_ffg, xn, gu + (size_t)seq * FD, FD, H, seq);
    for (int s = 0; s < seq; s++) {
        float *g = gu + (size_t)s * FD;
        const float *u = gu + (size_t)seq * FD + (size_t)s * FD;
        for (int i = 0; i < FD; i++) g[i] = silu(g[i]) * u[i];
    }
    if (convrot_on) rotate_rows(gu, seq, FD);
    gemm_int8_f32_batched(b->q_ff2, b->rs_ff2, gu, y, H, FD, seq);
    for (int s = 0; s < seq; s++) {
        const float *gate = adaln + (size_t)adaln_idx[s] * 6 * H + 5 * H;  /* per-channel, see above */
        float *xi = x + (size_t)s * H;
        const float *yi = y + (size_t)s * H;
        for (int i = 0; i < H; i++) xi[i] += gate[i] * yi[i];
    }
    FDBG("x_mlp", x, (size_t)seq * H);
}

static int h3_init(const char *dir) {
    if (initialized) return 0;
    if (!dir || !*dir) dir = getenv("H3_WEIGHTS_DIR");
    if (dir && *dir) strncpy(weights_dir, dir, 1023);

    /* ConvRot flag: written by tools/export_h3_int8.c next to the weights it describes, so it cannot
     * disagree with them. Absent or unreadable means "plain row-wise quantisation". */
    {
        char flag[2048];
        snprintf(flag, sizeof flag, "%s/convrot", weights_dir);
        FILE *ff = fopen(flag, "rb");
        if (ff) {
            int v = 0;
            if (fscanf(ff, "%d", &v) == 1 && v == 1) convrot_on = 1;
            fclose(ff);
        }
    }

    printf("[H3] Loading %d blocks from %s (convrot=%d)...\n", H3_LAYERS, weights_dir, convrot_on);
    for (int bl = 0; bl < H3_LAYERS; bl++) {
        if (load_block(bl) != 0) {
            fprintf(stderr, "Failed to load block %d\n", bl);
            return -1;
        }
        if (bl % 10 == 0) printf("  Block %d/%d loaded\n", bl, H3_LAYERS);
    }

    /* Final layer */
    final_norm_w = load_file("final_layer_norm_weight.f32", H3_HIDDEN * sizeof(float));
    final_video_w = load_file("final_layer_video_out_weight.f32", H3_VIDEO_PATCH * H3_HIDDEN * sizeof(float));
    final_video_b = load_file("final_layer_video_out_bias.f32", H3_VIDEO_PATCH * sizeof(float));
    /* The latent round trip is not optional: without these three the engine can load 50 blocks and
     * still have no way to turn a latent into tokens or a hidden state back into a latent. */
    video_patch_w = load_file("video_patch_proj_weight.f32", H3_VIDEO_PATCH * H3_HIDDEN * sizeof(float));
    video_patch_b = load_file("video_patch_proj_bias.f32", H3_HIDDEN * sizeof(float));
    adaln_table = load_file("adaln_t_table.f32", (size_t)H3_ADALN_GRID * H3_TE_DIM * sizeof(float));
    /* Audio half. The reference forward always carries audio rows in the packed sequence (tag 2) and
     * requires audio_x, so audio_patch_proj/audio_out are not an optional output head -- without them
     * the video rows are missing attention context. 32 = audio_latents_dim. */
    audio_patch_w = load_file("audio_patch_proj_weight.f32", 32u * H3_HIDDEN * sizeof(float));
    audio_patch_b = load_file("audio_patch_proj_bias.f32", H3_HIDDEN * sizeof(float));
    final_audio_w = load_file("final_layer_audio_out_weight.f32", 32u * H3_HIDDEN * sizeof(float));
    final_audio_b = load_file("final_layer_audio_out_bias.f32", 32u * sizeof(float));
    if (refiner_init() != 0) return -1;
    final_adaln_w = load_file("final_layer_adaln_w.f32", 2u * H3_HIDDEN * H3_TE_DIM * sizeof(float));
    final_adaln_b = load_file("final_layer_adaln_b.f32", 2u * H3_HIDDEN * sizeof(float));

    initialized = 1;
    printf("[H3] Engine ready\n");
    return 0;
}

/* ---- conditioning stage: condition_proj + token_refiner ----------------------------------------
 *
 * Reference MiniMaxH3DiTModel._encode_condition (dit/_impl.py:1206-1240):
 *
 *     text_rows = prompt_embeds[:text_length]      # [T, 5120]
 *     projected = condition_proj(text_rows)        # [T, 5376]
 *     refined   = token_refiner(projected)         # 2 pre-LN blocks, then RMSNorm
 *
 * MiniMaxH3TokenRefinerBlock.forward is a plain transformer block -- no AdaLN, no RoPE:
 *
 *     h = h + attn(norm1(h));  h = h + mlp(norm2(h))
 *
 * The engine used to skip all of this and feed raw embeddings in at hidden width, so the DiT never
 * saw the conditioning distribution it was trained on. This stage is request-static: it runs once per
 * take, not once per step.
 */
typedef struct {
    int8_t *q, *k, *v, *out, *ff1, *ffg, *ff2;
    float *rs_q, *rs_k, *rs_v, *rs_out, *rs_ff1, *rs_ffg, *rs_ff2;
    float *qn, *kn, *norm1, *norm2;
} refiner_block_t;

static refiner_block_t refb[2];
static int8_t *cp_w;
static float *cp_sc, *cp_b, *ref_final_norm;
static int have_refiner;

static void *load_bytes(const char *label, size_t bytes)
{
    char path[2048];
    snprintf(path, sizeof path, "%s/%s", weights_dir, label);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    void *buf = malloc(bytes);
    if (!buf || fread(buf, 1, bytes, f) != bytes) { free(buf); fclose(f); return NULL; }
    fclose(f);
    return buf;
}

static int refiner_init(void)
{
    const int H = H3_HIDDEN, IH = H3_INNER, FD = H3_FFN;
    cp_w = (int8_t *)load_bytes("condition_proj.i8", (size_t)H * 5120u);
    cp_sc = (float *)load_bytes("condition_proj.scale", (size_t)H * sizeof(float));
    cp_b = (float *)load_bytes("condition_proj_bias.f32", (size_t)H * sizeof(float));
    ref_final_norm = (float *)load_bytes("token_refiner_final_norm.f32", (size_t)H * sizeof(float));
    if (!cp_w || !cp_sc || !cp_b || !ref_final_norm) {
        fprintf(stderr, "[H3] no conditioning stage in %s (condition_proj/token_refiner missing) - "
                        "text rows stay raw\n", weights_dir);
        return 0;
    }
    for (int r = 0; r < 2; r++) {
        refiner_block_t *b = &refb[r];
        char l[128];
#define RL(dst, suffix, bytes) do { snprintf(l, sizeof l, "refiner_b%d_%s", r, suffix); \
        dst = load_bytes(l, bytes); if (!dst) { fprintf(stderr, "[H3] missing %s\n", l); return -1; } } while (0)
        RL(b->q, "q.i8", (size_t)IH * H);
        RL(b->k, "k.i8", (size_t)IH * H);
        RL(b->v, "v.i8", (size_t)IH * H);
        RL(b->out, "out.i8", (size_t)H * IH);
        RL(b->ff1, "ff1.i8", (size_t)FD * H);
        RL(b->ffg, "ffg.i8", (size_t)FD * H);
        RL(b->ff2, "ff2.i8", (size_t)H * FD);
        RL(b->rs_q, "q.scale", (size_t)IH * sizeof(float));
        RL(b->rs_k, "k.scale", (size_t)IH * sizeof(float));
        RL(b->rs_v, "v.scale", (size_t)IH * sizeof(float));
        RL(b->rs_out, "out.scale", (size_t)H * sizeof(float));
        RL(b->rs_ff1, "ff1.scale", (size_t)FD * sizeof(float));
        RL(b->rs_ffg, "ffg.scale", (size_t)FD * sizeof(float));
        RL(b->rs_ff2, "ff2.scale", (size_t)H * sizeof(float));
        RL(b->qn, "qn.f32", (size_t)H3_HEAD_DIM * sizeof(float));
        RL(b->kn, "kn.f32", (size_t)H3_HEAD_DIM * sizeof(float));
        RL(b->norm1, "norm1.f32", (size_t)H * sizeof(float));
        RL(b->norm2, "norm2.f32", (size_t)H * sizeof(float));
#undef RL
    }
    have_refiner = 1;
    printf("[H3] Conditioning stage: condition_proj + 2 token-refiner blocks\n");
    return 0;
}

/* AVX2 attention. Measured, not assumed: the scalar path runs at 1.5 GFLOP/s, and at 5,078 tokens
 * (a 480x832 13-frame take) one block call took 248 s -- 3.4 hours per denoise step, days per clip.
 * The dot products are the reason: they were `double` scalar loops, one multiply-add per element.
 *
 * Numerics: f32 with 8-lane accumulation (8 independent partial sums, then a horizontal add), which is
 * at least as accurate as a long f32 chain and close to the f64 reference. The softmax is a max-
 * subtracted expf sum, identical in form to the scalar path.
 */
/* Vector exp, relative error ~1e-7: n = round(x/ln2), r = x - n*ln2, 6-term series, then 2^n by
 * exponent-field arithmetic. The softmax is the hot loop at take sizes -- 1.4 G expf calls per block at
 * 5,078 tokens -- and scalar expf costs more there than the dot products do. */
static inline __m256 exp256_ps(__m256 x)
{
    x = _mm256_min_ps(x, _mm256_set1_ps(88.0f));
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.6931471805599453f), x);
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i ni = _mm256_cvtps_epi32(n);
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

static inline float hsum256_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    __m128 s2 = _mm_add_ps(lo, sh);
    s2 = _mm_add_ss(s2, _mm_movehl_ps(s2, s2));
    return _mm_cvtss_f32(s2);
}

static inline float hmax256_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_max_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    __m128 s2 = _mm_max_ps(lo, sh);
    s2 = _mm_max_ss(s2, _mm_movehl_ps(s2, s2));
    return _mm_cvtss_f32(s2);
}

static void attention_avx2(const float *q, const float *k, const float *v, float *out, int n,
                           int IH, int HD, int heads, int qpkv)
{
    const float ascale = 1.0f / sqrtf((float)HD);
    const int hd8 = HD & ~7;

    /* Heads are independent: split them across threads. Each thread needs its own score rows, so the
     * per-thread buffer replaces the shared global one (H3_QBLK * n floats, ~20 MB at take size). */
    /* One score pool, allocated ONCE: a malloc per head was faulting in 2.6 MB of fresh pages 56 times
     * per attention call, which cost more than the arithmetic at take size. */
    const size_t per_thread = (size_t)H3_QBLK * (size_t)n;
    int nth = 1;
#ifdef _OPENMP
    nth = omp_get_max_threads();
#endif
    float *pool = (float *)malloc((size_t)nth * per_thread * sizeof(float));
    if (!pool) return;

#pragma omp parallel for schedule(static)
    for (int h = 0; h < heads; h++) {
        const int kvh = h / qpkv;
        float *my_scores = pool + (size_t)(omp_get_thread_num()) * per_thread;
        for (int q0 = 0; q0 < n; q0 += H3_QBLK) {
            const int qn = (n - q0 < H3_QBLK) ? n - q0 : H3_QBLK;
            for (int i = 0; i < qn; i++) {
                const float *qi = q + (size_t)(q0 + i) * IH + (size_t)h * HD;
                float *row = my_scores + (size_t)i * n;

                __m256 vmx = _mm256_set1_ps(-INFINITY);
                const __m256 vasc = _mm256_set1_ps(ascale);
                int j = 0;
                /* Four keys per pass: one accumulator per key hides the FMA latency. A single
                 * accumulator runs at ~5.5 GFLOP/s because every 8-wide FMA chain stalls on its own
                 * dependency; four independent chains keep the pipeline busy. */
                for (; j + 4 <= n; j += 4) {
                    const float *k0 = k + (size_t)(j + 0) * IH + (size_t)kvh * HD;
                    const float *k1 = k + (size_t)(j + 1) * IH + (size_t)kvh * HD;
                    const float *k2 = k + (size_t)(j + 2) * IH + (size_t)kvh * HD;
                    const float *k3 = k + (size_t)(j + 3) * IH + (size_t)kvh * HD;
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                    int d = 0;
                    for (; d < hd8; d += 8) {
                        const __m256 qv = _mm256_loadu_ps(qi + d);
                        a0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k0 + d), a0);
                        a1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k1 + d), a1);
                        a2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k2 + d), a2);
                        a3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k3 + d), a3);
                    }
                    float d0 = hsum256_ps(a0), d1 = hsum256_ps(a1);
                    float d2 = hsum256_ps(a2), d3 = hsum256_ps(a3);
                    for (; d < HD; d++) {
                        d0 += qi[d] * k0[d]; d1 += qi[d] * k1[d];
                        d2 += qi[d] * k2[d]; d3 += qi[d] * k3[d];
                    }
                    const __m256 s0 = _mm256_mul_ps(_mm256_set1_ps(d0), vasc);
                    const __m256 s1 = _mm256_mul_ps(_mm256_set1_ps(d1), vasc);
                    const __m256 s2 = _mm256_mul_ps(_mm256_set1_ps(d2), vasc);
                    const __m256 s3 = _mm256_mul_ps(_mm256_set1_ps(d3), vasc);
                    float tmp[8];
                    _mm256_storeu_ps(tmp, s0); row[j + 0] = tmp[0];
                    _mm256_storeu_ps(tmp, s1); row[j + 1] = tmp[0];
                    _mm256_storeu_ps(tmp, s2); row[j + 2] = tmp[0];
                    _mm256_storeu_ps(tmp, s3); row[j + 3] = tmp[0];
                    vmx = _mm256_max_ps(vmx, _mm256_max_ps(_mm256_max_ps(s0, s1), _mm256_max_ps(s2, s3)));
                }
                for (; j < n; j++) {
                    const float *kj = k + (size_t)j * IH + (size_t)kvh * HD;
                    __m256 acc = _mm256_setzero_ps();
                    int d = 0;
                    for (; d < hd8; d += 8)
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(qi + d), _mm256_loadu_ps(kj + d), acc);
                    float dot = hsum256_ps(acc);
                    for (; d < HD; d++) dot += qi[d] * kj[d];
                    const float sv = dot * ascale;
                    row[j] = sv;
                    vmx = _mm256_max_ps(vmx, _mm256_set1_ps(sv));
                }

                const float mx = hmax256_ps(vmx);
                float sum = 0.0f;
                {
                    const __m256 vmx_s = _mm256_set1_ps(mx);
                    __m256 vsum = _mm256_setzero_ps();
                    int j = 0;
                    for (; j + 8 <= n; j += 8) {
                        const __m256 e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(row + j), vmx_s));
                        _mm256_storeu_ps(row + j, e);
                        vsum = _mm256_add_ps(vsum, e);
                    }
                    sum = hsum256_ps(vsum);
                    for (; j < n; j++) {
                        const float e = expf(row[j] - mx);
                        row[j] = e;
                        sum += e;
                    }
                }
                const float inv = (sum > 0.0f) ? 1.0f / sum : 0.0f;

                float *oi = out + (size_t)(q0 + i) * IH + (size_t)h * HD;
                for (int d = 0; d < HD; d++) oi[d] = 0.0f;
                for (int j = 0; j < n; j++) {
                    const float w = row[j] * inv;
                    const __m256 wv = _mm256_set1_ps(w);
                    const float *vj = v + (size_t)j * IH + (size_t)kvh * HD;
                    int d = 0;
                    for (; d < hd8; d += 8)
                        _mm256_storeu_ps(oi + d,
                                         _mm256_fmadd_ps(wv, _mm256_loadu_ps(vj + d),
                                                         _mm256_loadu_ps(oi + d)));
                    for (; d < HD; d++) oi[d] += w * vj[d];
                }
            }
        }
    }
    free(pool);
}

/* ---- Cross-modal query routing -------------------------------------------------------------
 *
 * H3 puts text, audio and video rows in ONE attention sequence, so every query reads every key.
 * That is what gives the model its lip-sync, and it is also why rewriting `overall_soundscape:`
 * remodels the set and why dubbing a line into another language recasts the cast: the audio rows
 * are keys the video rows read, and vice versa.
 *
 * Routing keeps one forward pass and gives each query segment its own key gains:
 *
 *     score(q, k) += log2(gain[segment(q)][segment(k)])
 *
 * A gain of 0 is an exact -inf mask, so audio queries stop reading video keys entirely (a
 * "sight-to-sound firewall": the soundtrack can no longer see the picture), or video queries stop
 * reading a second text block, and so on. Nothing is retrained and NFE does not change.
 *
 * Configured by H3_ROUTE, comma separated `src>dst=gain` over the segment names text, audio, video,
 * pad (e.g. H3_ROUTE="audio>video=0"). Unset means every gain is 1 and the score path is byte-for-
 * byte the path it was before this existed.
 */
#define H3_ROUTE_MAXSEG 4
enum { H3_SEG_TEXT = 0, H3_SEG_AUDIO = 1, H3_SEG_VIDEO = 2, H3_SEG_PAD = 3 };

static int g_route_on = 0;
static int g_route_nseg = 3;
static int g_route_start[H3_ROUTE_MAXSEG + 1];          /* row offsets, [nseg+1] */
static float g_route_gain[H3_ROUTE_MAXSEG][H3_ROUTE_MAXSEG];

static const char *const route_names[H3_ROUTE_MAXSEG] = { "text", "audio", "video", "pad" };

static int route_name_to_seg(const char *s, size_t len) {
    for (int i = 0; i < H3_ROUTE_MAXSEG; i++)
        if (strlen(route_names[i]) == len && !strncmp(s, route_names[i], len)) return i;
    return -1;
}

/* Called once the segment boundaries are known: [text | audio | video | pad]. */
static void route_layout(int n_text, int n_audio, int n_video, int n_pad) {
    g_route_start[H3_SEG_TEXT] = 0;
    g_route_start[H3_SEG_AUDIO] = n_text;
    g_route_start[H3_SEG_VIDEO] = n_text + n_audio;
    g_route_start[H3_SEG_PAD] = n_text + n_audio + n_video;
    g_route_start[H3_ROUTE_MAXSEG] = n_text + n_audio + n_video + n_pad;
    g_route_nseg = (n_pad > 0) ? 4 : 3;
}

static void route_init(void) {
    for (int i = 0; i < H3_ROUTE_MAXSEG; i++)
        for (int j = 0; j < H3_ROUTE_MAXSEG; j++) g_route_gain[i][j] = 1.0f;

    const char *spec = getenv("H3_ROUTE");
    if (!spec || !spec[0]) return;

    char buf[512];
    snprintf(buf, sizeof buf, "%s", spec);
    for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
        char *gt = strchr(tok, '>');
        char *eq = strchr(tok, '=');
        if (!gt || !eq || eq < gt) {
            fprintf(stderr, "[H3] H3_ROUTE: cannot parse '%s' (want src>dst=gain)\n", tok);
            continue;
        }
        const int src = route_name_to_seg(tok, (size_t)(gt - tok));
        const int dst = route_name_to_seg(gt + 1, (size_t)(eq - gt - 1));
        const float g = (float)atof(eq + 1);
        if (src < 0 || dst < 0) {
            fprintf(stderr, "[H3] H3_ROUTE: unknown segment in '%s' (text, audio, video, pad)\n", tok);
            continue;
        }
        g_route_gain[src][dst] = g;
        g_route_on = 1;
    }
    if (g_route_on) {
        printf("[H3] route: ");
        for (int i = 0; i < H3_ROUTE_MAXSEG; i++)
            for (int j = 0; j < H3_ROUTE_MAXSEG; j++)
                if (g_route_gain[i][j] != 1.0f)
                    printf("%s>%s=%.3g ", route_names[i], route_names[j], g_route_gain[i][j]);
        printf(NLE);
    }
}

static int route_seg_of_row(int row) {
    for (int i = g_route_nseg - 1; i >= 0; i--)
        if (row >= g_route_start[i]) return i;
    return 0;
}

/* log2 gain per (query segment, key row): the additive bias the score path consumes. */
static float *route_key_bias(int n) {
    if (!g_route_on) return NULL;
    float *b = (float *)malloc((size_t)g_route_nseg * (size_t)n * sizeof(float));
    if (!b) { fprintf(stderr, "[H3] route: OOM for key bias\n"); return NULL; }
    for (int qs = 0; qs < g_route_nseg; qs++)
        for (int j = 0; j < n; j++) {
            const float g = g_route_gain[qs][route_seg_of_row(j)];
            b[(size_t)qs * n + j] = (g > 0.0f) ? log2f(g) : -INFINITY;
        }
    return b;
}

/* Key-blocked (flash-style) attention. Replaces the row-at-a-time loop whose K/V reads had a
 * 28,672-byte stride and no reuse: measured 2.5 GFLOPS per thread, scaling dead past four threads.
 *
 * Here a 256-key panel (256 x 128 x 4 B = 128 KB) is held in L2 and swept by 128 query rows before the
 * next panel is fetched, so every K/V byte is reused 128 times instead of being re-streamed per row.
 * The softmax is the online (running max / running sum) form, which is exact up to the usual
 * rescaling rounding -- verify against the scalar path, do not assume it.
 */
#define H3_QB 128
#define H3_KB 256

static void attention_tiled(const float *q, const float *k, const float *v, float *out, int n,
                            int IH, int HD, int heads, int qpkv)
{
    const float ascale = 1.0f / sqrtf((float)HD);
    const int hd8 = HD & ~7;
    const size_t acc_n = (size_t)H3_QB * (size_t)HD;
    const size_t sc_n = (size_t)H3_QB * (size_t)H3_KB;
    const size_t per_thread = acc_n + sc_n + 2u * (size_t)H3_QB;

    int nth = 1;
#ifdef _OPENMP
    nth = omp_get_max_threads();
#endif
    float *pool = (float *)malloc((size_t)nth * per_thread * sizeof(float));
    if (!pool) return;
    /* Cross-modal routing bias, [query segment][key row]; NULL when H3_ROUTE is unset. */
    const float *kb = route_key_bias(n);

#pragma omp parallel for schedule(static)
    for (int h = 0; h < heads; h++) {
        float *acc = pool + (size_t)omp_get_thread_num() * per_thread;
        float *sc = acc + acc_n;
        float *rowm = sc + sc_n;
        float *rowl = rowm + H3_QB;
        const int kvh = h / qpkv;
        const __m256 vasc = _mm256_set1_ps(ascale);

        for (int i0 = 0; i0 < n; i0 += H3_QB) {
            const int qn = (n - i0 < H3_QB) ? n - i0 : H3_QB;
            for (int i = 0; i < qn; i++) {
                rowm[i] = -INFINITY;
                rowl[i] = 0.0f;
                float *a = acc + (size_t)i * HD;
                for (int d = 0; d < HD; d++) a[d] = 0.0f;
            }

            for (int j0 = 0; j0 < n; j0 += H3_KB) {
                const int kn = (n - j0 < H3_KB) ? n - j0 : H3_KB;

                for (int i = 0; i < qn; i++) {
                    const float *qi = q + (size_t)(i0 + i) * IH + (size_t)h * HD;
                    float *row = sc + (size_t)i * H3_KB;
                    int j = 0;
                    for (; j + 4 <= kn; j += 4) {
                        const float *k0 = k + (size_t)(j0 + j + 0) * IH + (size_t)kvh * HD;
                        const float *k1 = k + (size_t)(j0 + j + 1) * IH + (size_t)kvh * HD;
                        const float *k2 = k + (size_t)(j0 + j + 2) * IH + (size_t)kvh * HD;
                        const float *k3 = k + (size_t)(j0 + j + 3) * IH + (size_t)kvh * HD;
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                        int d = 0;
                        for (; d < hd8; d += 8) {
                            const __m256 qv = _mm256_loadu_ps(qi + d);
                            a0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k0 + d), a0);
                            a1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k1 + d), a1);
                            a2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k2 + d), a2);
                            a3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k3 + d), a3);
                        }
                        float d0 = hsum256_ps(a0), d1 = hsum256_ps(a1);
                        float d2 = hsum256_ps(a2), d3 = hsum256_ps(a3);
                        for (; d < HD; d++) {
                            const float qv = qi[d];
                            d0 += qv * k0[d]; d1 += qv * k1[d];
                            d2 += qv * k2[d]; d3 += qv * k3[d];
                        }
                        row[j + 0] = d0 * ascale;
                        row[j + 1] = d1 * ascale;
                        row[j + 2] = d2 * ascale;
                        row[j + 3] = d3 * ascale;
                    }
                    for (; j < kn; j++) {
                        const float *kj = k + (size_t)(j0 + j) * IH + (size_t)kvh * HD;
                        __m256 a0 = _mm256_setzero_ps();
                        int d = 0;
                        for (; d < hd8; d += 8)
                            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qi + d), _mm256_loadu_ps(kj + d), a0);
                        float dot = hsum256_ps(a0);
                        for (; d < HD; d++) dot += qi[d] * kj[d];
                        row[j] = dot * ascale;
                    }
                    /* Routing: log2 gain per key, one pass over the score row instead of a branch
                     * per score. row[] covers keys j0..j0+kn-1 for this (query, key block). */
                    if (kb) {
                        const float *kbr = kb + (size_t)route_seg_of_row(i0 + i) * (size_t)n + j0;
                        for (int t = 0; t < kn; t++) row[t] += kbr[t];
                    }
                    (void)vasc;
                }

                for (int i = 0; i < qn; i++) {
                    float *row = sc + (size_t)i * H3_KB;
                    float bmax = row[0];
                    for (int j = 1; j < kn; j++)
                        if (row[j] > bmax) bmax = row[j];
                    const float m_old = rowm[i];
                    const float m_new = (bmax > m_old) ? bmax : m_old;
                    /* exp2f(x*log2e) is the same value as expf(x) to the last ulp and avoids expf's
                     * extra range reduction; softmax is scale invariant so the base change is exact. */
                    const float corr = (m_old == -INFINITY) ? 0.0f : exp2f((m_old - m_new) * 1.4426950408889634f);
                    float *a = acc + (size_t)i * HD;
                    if (corr != 1.0f) {
                        const __m256 vc = _mm256_set1_ps(corr);
                        int d = 0;
                        for (; d < hd8; d += 8)
                            _mm256_storeu_ps(a + d, _mm256_mul_ps(_mm256_loadu_ps(a + d), vc));
                        for (; d < HD; d++) a[d] *= corr;
                    }
                    float sum = 0.0f;
                    for (int j = 0; j < kn; j++) {
                        const float w = exp2f((row[j] - m_new) * 1.4426950408889634f);
                        row[j] = w;
                        sum += w;
                    }
                    rowl[i] = rowl[i] * corr + sum;
                    rowm[i] = m_new;
                }

                /* P*V, register tiled: four queries x sixteen lanes, keys swept once. The obvious
                 * i-then-j form had two defects -- the accumulator round-tripped through memory on every
                 * 8 MACs (`storeu(a+d, fmadd(..., loadu(a+d)))`), and every query row re-read the whole V
                 * block, so a 128-query x 256-key tile moved 16 MB of V instead of 128 KB. Here each V
                 * element is loaded once and feeds four queries from registers. Rows past the tile are
                 * clamped to the last valid query so the inner loop stays branch-free; their results are
                 * simply not stored. */
                for (int i = 0; i < qn; i += 4) {
                    const int ir = (i + 4 <= qn) ? 4 : qn - i;
                    const float *rp[4];
                    for (int k = 0; k < 4; k++)
                        rp[k] = sc + (size_t)((i + k < qn) ? (i + k) : (qn - 1)) * H3_KB;
                    int dc = 0;
                    for (; dc + 16 <= HD; dc += 16) {
                        /* continue from whatever previous key blocks left in acc, not from zero */
                        const float *q0 = acc + (size_t)(i + ((ir > 0) ? 0 : 0)) * HD + dc;
                        const float *q1 = acc + (size_t)(i + ((ir > 1) ? 1 : ir - 1)) * HD + dc;
                        const float *q2 = acc + (size_t)(i + ((ir > 2) ? 2 : ir - 1)) * HD + dc;
                        const float *q3 = acc + (size_t)(i + ((ir > 3) ? 3 : ir - 1)) * HD + dc;
                        __m256 a00 = _mm256_loadu_ps(q0), a01 = _mm256_loadu_ps(q0 + 8);
                        __m256 a10 = _mm256_loadu_ps(q1), a11 = _mm256_loadu_ps(q1 + 8);
                        __m256 a20 = _mm256_loadu_ps(q2), a21 = _mm256_loadu_ps(q2 + 8);
                        __m256 a30 = _mm256_loadu_ps(q3), a31 = _mm256_loadu_ps(q3 + 8);
                        for (int j = 0; j < kn; j++) {
                            const float *vj = v + (size_t)(j0 + j) * IH + (size_t)kvh * HD + dc;
                            const __m256 v0 = _mm256_loadu_ps(vj);
                            const __m256 v1 = _mm256_loadu_ps(vj + 8);
                            const __m256 w0 = _mm256_set1_ps(rp[0][j]);
                            const __m256 w1 = _mm256_set1_ps(rp[1][j]);
                            const __m256 w2 = _mm256_set1_ps(rp[2][j]);
                            const __m256 w3 = _mm256_set1_ps(rp[3][j]);
                            a00 = _mm256_fmadd_ps(w0, v0, a00);
                            a01 = _mm256_fmadd_ps(w0, v1, a01);
                            a10 = _mm256_fmadd_ps(w1, v0, a10);
                            a11 = _mm256_fmadd_ps(w1, v1, a11);
                            a20 = _mm256_fmadd_ps(w2, v0, a20);
                            a21 = _mm256_fmadd_ps(w2, v1, a21);
                            a30 = _mm256_fmadd_ps(w3, v0, a30);
                            a31 = _mm256_fmadd_ps(w3, v1, a31);
                        }
                        if (ir > 0) { _mm256_storeu_ps(acc + (size_t)(i + 0) * HD + dc, a00);
                                      _mm256_storeu_ps(acc + (size_t)(i + 0) * HD + dc + 8, a01); }
                        if (ir > 1) { _mm256_storeu_ps(acc + (size_t)(i + 1) * HD + dc, a10);
                                      _mm256_storeu_ps(acc + (size_t)(i + 1) * HD + dc + 8, a11); }
                        if (ir > 2) { _mm256_storeu_ps(acc + (size_t)(i + 2) * HD + dc, a20);
                                      _mm256_storeu_ps(acc + (size_t)(i + 2) * HD + dc + 8, a21); }
                        if (ir > 3) { _mm256_storeu_ps(acc + (size_t)(i + 3) * HD + dc, a30);
                                      _mm256_storeu_ps(acc + (size_t)(i + 3) * HD + dc + 8, a31); }
                    }
                    for (; dc < HD; dc++) {
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        for (int j = 0; j < kn; j++) {
                            const float vv = v[(size_t)(j0 + j) * IH + (size_t)kvh * HD + dc];
                            s0 += rp[0][j] * vv;
                            s1 += rp[1][j] * vv;
                            s2 += rp[2][j] * vv;
                            s3 += rp[3][j] * vv;
                        }
                        if (ir > 0) acc[(size_t)(i + 0) * HD + dc] += s0;
                        if (ir > 1) acc[(size_t)(i + 1) * HD + dc] += s1;
                        if (ir > 2) acc[(size_t)(i + 2) * HD + dc] += s2;
                        if (ir > 3) acc[(size_t)(i + 3) * HD + dc] += s3;
                    }
                }
            }

            for (int i = 0; i < qn; i++) {
                const float *a = acc + (size_t)i * HD;
                const float inv = (rowl[i] > 0.0f) ? 1.0f / rowl[i] : 0.0f;
                float *oi = out + (size_t)(i0 + i) * IH + (size_t)h * HD;
                const __m256 vi = _mm256_set1_ps(inv);
                int d = 0;
                for (; d < hd8; d += 8)
                    _mm256_storeu_ps(oi + d, _mm256_mul_ps(_mm256_loadu_ps(a + d), vi));
                for (; d < HD; d++) oi[d] = a[d] * inv;
            }
        }
    }
    free(pool);
    free((void *)kb);
}

/* Dispatch: AVX2 by default, scalar on request (H3_ATTN_SCALAR=1) for A/B and for bisecting a parity
 * regression back to the numerics rather than to the maths. */
static void attention_full(const float *q, const float *k, const float *v, float *out, int n,
                           int IH, int HD, int heads, int qpkv)
{
    const char *sc = getenv("H3_ATTN_SCALAR");
    /* Routing is implemented in the key-blocked path only. Falling back to the scalar or simple path
     * with H3_ROUTE set would report a firewall that was never applied, so routing wins. */
    if (g_route_on && ((sc && sc[0] && sc[0] != '0') || getenv("H3_ATTN_SIMPLE")))
        fprintf(stderr, "[H3] route: H3_ATTN_SCALAR/H3_ATTN_SIMPLE ignored, routing needs the tiled path\n");
    if (sc && sc[0] && sc[0] != '0' && !g_route_on) {
        attention_scalar(q, k, v, out, n, IH, HD, heads, qpkv);
        return;
    }
    /* DEFAULT: key-blocked. Verified at n = 216, 256, 300, 512, 1024, 2048, 5078 -- identical checksum
     * to the scalar path at every size (e.g. n=2048: -29.288, n=5078: -71.933) and 7x faster at take size.
     * `H3_ATTN_SIMPLE=1` keeps the row-at-a-time AVX2 path for A/B; `H3_ATTN_SCALAR=1` the f64 reference. */
    if (getenv("H3_ATTN_SIMPLE") && !g_route_on) {
        attention_avx2(q, k, v, out, n, IH, HD, heads, qpkv);
        return;
    }
    attention_tiled(q, k, v, out, n, IH, HD, heads, qpkv);
}

/* Scalar reference path. Keep it: it is the A/B baseline (H3_ATTN_SCALAR=1) and the definition the
 * hand-verified refiner gate was written against. */
static void attention_scalar(const float *q, const float *k, const float *v, float *out, int n,
                             int IH, int HD, int heads, int qpkv)
{
    const float ascale = 1.0f / sqrtf((float)HD);
    for (int h = 0; h < heads; h++) {
        const int kvh = h / qpkv;
        for (int q0 = 0; q0 < n; q0 += H3_QBLK) {
            const int qn = (n - q0 < H3_QBLK) ? n - q0 : H3_QBLK;
            for (int i = 0; i < qn; i++) {
                const float *qi = q + (size_t)(q0 + i) * IH + (size_t)h * HD;
                float *row = scores + (size_t)i * n;
                float mx = -INFINITY;
                for (int j = 0; j < n; j++) {
                    const float *kj = k + (size_t)j * IH + (size_t)kvh * HD;
                    double dot = 0.0;
                    for (int d = 0; d < HD; d++) dot += (double)qi[d] * kj[d];
                    const float sv = (float)dot * ascale;
                    row[j] = sv;
                    if (sv > mx) mx = sv;
                }
                double sum = 0.0;
                for (int j = 0; j < n; j++) { const float e = expf(row[j] - mx); row[j] = e; sum += e; }
                const float inv_sum = (float)(1.0 / sum);
                float *oi = out + (size_t)(q0 + i) * IH + (size_t)h * HD;
                for (int d = 0; d < HD; d++) oi[d] = 0.0f;
                for (int j = 0; j < n; j++) {
                    const float w = row[j] * inv_sum;
                    if (w == 0.0f) continue;
                    const float *vj = v + (size_t)j * IH + (size_t)kvh * HD;
                    for (int d = 0; d < HD; d++) oi[d] += w * vj[d];
                }
            }
        }
    }
}

/* text5120 [T][5120] -> rows [T][H] (projected + refined + final-normed). */
static int conditioning_encode(const float *text5120, int T, float *rows)
{
    const int H = H3_HIDDEN, IH = H3_INNER, HD = H3_HEAD_DIM, FD = H3_FFN;
    const int heads = H3_HEADS, qpkv = 1;  /* no GQA; see forward_block */
    if (!have_refiner) {
        /* Fatal, not a fallback. The text encoder is 5120 wide; copying 5120 floats per row into a
         * 5376-wide row is an out-of-bounds read that produced rms 1e14 garbage and looked like a
         * numerical mystery. A parity engine does not run without its weights. */
        fprintf(stderr, "[H3] FATAL: 5120-dim text needs condition_proj + token_refiner; they are "
                        "not in %s\n", weights_dir);
        return -1;
    }
    if (ensure_scratch(T) != 0) return -1;
    float *h = malloc((size_t)T * H * sizeof(float));
    float *xn = malloc((size_t)T * H * sizeof(float));
    float *q = malloc((size_t)T * IH * sizeof(float));
    float *k = malloc((size_t)T * IH * sizeof(float));
    float *v = malloc((size_t)T * IH * sizeof(float));
    float *att = malloc((size_t)T * IH * sizeof(float));
    float *y = malloc((size_t)T * H * sizeof(float));
    float *gu = malloc((size_t)T * 2u * FD * sizeof(float));
    if (!h || !xn || !q || !k || !v || !att || !y || !gu) {
        fprintf(stderr, "OOM: conditioning stage for %d tokens\n", T);
        free(h); free(xn); free(q); free(k); free(v); free(att); free(y); free(gu);
        return -1;
    }

    /* condition_proj: [T,5120] x [H,5120]^T + bias */
    gemm_int8_f32_batched(cp_w, cp_sc, text5120, h, H, 5120, T);
    for (int s = 0; s < T; s++) {
        float *row = h + (size_t)s * H;
        for (int i = 0; i < H; i++) row[i] += cp_b[i];
    }

    for (int r = 0; r < 2; r++) {
        refiner_block_t *b = &refb[r];
        /* norm1 -> qkv -> per-head qk-norm (no RoPE) -> full attention -> out -> residual */
        for (int s = 0; s < T; s++) {
            const float *xi = h + (size_t)s * H;
            float *xo = xn + (size_t)s * H;
            double ss = 0.0;
            for (int i = 0; i < H; i++) ss += (double)xi[i] * xi[i];
            const float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
            for (int i = 0; i < H; i++) xo[i] = xi[i] * inv * b->norm1[i];
        }
        gemm_int8_f32_batched(b->q, b->rs_q, xn, q, IH, H, T);
        gemm_int8_f32_batched(b->k, b->rs_k, xn, k, IH, H, T);
        gemm_int8_f32_batched(b->v, b->rs_v, xn, v, IH, H, T);
        for (int s = 0; s < T; s++) {
            for (int hh = 0; hh < heads; hh++) {
                float *qr = q + (size_t)s * IH + (size_t)hh * HD;
                float *kr = k + (size_t)s * IH + (size_t)hh * HD;
                double qss = 0.0, kss = 0.0;
                for (int d = 0; d < HD; d++) { qss += (double)qr[d] * qr[d]; kss += (double)kr[d] * kr[d]; }
                const float qinv = (float)(1.0 / sqrt(qss / HD + 1e-5));
                const float kinv = (float)(1.0 / sqrt(kss / HD + 1e-5));
                for (int d = 0; d < HD; d++) {
                    qr[d] = qr[d] * qinv * b->qn[d];
                    kr[d] = kr[d] * kinv * b->kn[d];
                }
            }
        }
        attention_full(q, k, v, att, T, IH, HD, heads, qpkv);
        gemm_int8_f32_batched(b->out, b->rs_out, att, y, H, IH, T);
        for (size_t i = 0; i < (size_t)T * H; i++) h[i] += y[i];

        /* norm2 -> fc1 (gate, up) -> silu*up -> fc2 -> residual */
        for (int s = 0; s < T; s++) {
            const float *xi = h + (size_t)s * H;
            float *xo = xn + (size_t)s * H;
            double ss = 0.0;
            for (int i = 0; i < H; i++) ss += (double)xi[i] * xi[i];
            const float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
            for (int i = 0; i < H; i++) xo[i] = xi[i] * inv * b->norm2[i];
        }
        gemm_int8_f32_batched(b->ff1, b->rs_ff1, xn, gu, FD, H, T);
        gemm_int8_f32_batched(b->ffg, b->rs_ffg, xn, gu + (size_t)T * FD, FD, H, T);
        for (int s = 0; s < T; s++) {
            float *g = gu + (size_t)s * FD;
            const float *u = gu + (size_t)T * FD + (size_t)s * FD;
            for (int i = 0; i < FD; i++) g[i] = silu(g[i]) * u[i];
        }
        gemm_int8_f32_batched(b->ff2, b->rs_ff2, gu, y, H, FD, T);
        for (size_t i = 0; i < (size_t)T * H; i++) h[i] += y[i];
    }

    /* final_norm (RMSNorm, eps 1e-5) -> the text rows of the packed sequence */
    for (int s = 0; s < T; s++) {
        const float *xi = h + (size_t)s * H;
        float *xo = rows + (size_t)s * H;
        double ss = 0.0;
        for (int i = 0; i < H; i++) ss += (double)xi[i] * xi[i];
        const float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
        for (int i = 0; i < H; i++) xo[i] = xi[i] * inv * ref_final_norm[i];
    }

    free(h); free(xn); free(q); free(k); free(v); free(att); free(y); free(gu);
    return 0;
}

/* Main entry: run denoising loop with text conditioning */
int main(int argc, char **argv) {
    /* --rope-check <take-dir> <tokens>: report which rotary basis a take would use, without loading
     * any weights. Provided so operators can tell a wired take from a legacy one on the spot, and so
     * the wiring itself has a runtime artifact in CI. */
    if (argc >= 4 && strcmp(argv[1], "--rope-check") == 0) {
        const char *dir = argv[2];
        int tokens = atoi(argv[3]);
        float *c = (float *)malloc((size_t)tokens * H3_ROPE_DIM * sizeof(float));
        float *s = (float *)malloc((size_t)tokens * H3_ROPE_DIM * sizeof(float));
        if (!c || !s) {
            fprintf(stderr, "OOM\n");
            return 1;
        }
        int packed = wubumm_h3_rope_tables_from_dir(dir, tokens, c, s, 0);
        if (packed == 1) {
            printf("ROPE %s: packed (%d rows, 3 axes x 16 freqs)\n", dir, tokens);
        } else {
            printf("ROPE %s: LEGACY token-index basis (no positions.txt or mismatched)\n", dir);
        }
        free(c);
        free(s);
        return packed == 1 ? 0 : 3;
    }
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <text_embeds.f32> <output_latents.f32> [num_steps] [height] [width]\n"
                        "  env: H3_SHIFT (default 12.0), H3_SIGMA_POINTS, H3_LATENT_T, H3_SEED,\n"
                        "       H3_ROPE_PACKED=1 (refuse the legacy rotary basis)\n", argv[0]);
        return 1;
    }

    const char *text_path = argv[1];
    const char *output_path = argv[2];
    int num_steps = (argc > 3) ? atoi(argv[3]) : 4;
    int height = (argc > 4) ? atoi(argv[4]) : 480;
    int width = (argc > 5) ? atoi(argv[5]) : 832;
    if (height <= 0 || width <= 0 || (height % 16) || (width % 16)) {
        fprintf(stderr, "wubumm_h3_engine: %dx%d is not a whole token grid; both sides must be "
                        "multiples of 16\n", width, height);
        return 2;
    }
    if (h3_init(NULL) != 0) return 1;

    /* ---- text conditioning [seq, H] ---------------------------------------------------------- */
    FILE *f = fopen(text_path, "rb");
    if (!f) { perror("text_embeds"); return 1; }
    int seq = 0, text_dim = 0;
    if (fread(&seq, 4, 1, f) != 1 || fread(&text_dim, 4, 1, f) != 1 || seq <= 0 ||
        (text_dim != H3_TEXT_DIM && text_dim != H3_HIDDEN)) {
        fprintf(stderr, "text_embeds: expected [int32 seq][int32 %d][f32 seq*%d] (or the legacy "
                        "hidden-width %d), got %d x %d\n", H3_TEXT_DIM, H3_TEXT_DIM, H3_HIDDEN,
                seq, text_dim);
        fclose(f);
        return 1;
    }
    float *text_raw = malloc((size_t)seq * (size_t)text_dim * sizeof(float));
    if (!text_raw ||
        fread(text_raw, sizeof(float), (size_t)seq * (size_t)text_dim, f) != (size_t)seq * (size_t)text_dim) {
        fprintf(stderr, "text_embeds: short read\n");
        fclose(f);
        return 1;
    }
    fclose(f);
    printf("[H3] Text: %d tokens x %d\n", seq, text_dim);

    /* condition_proj + token_refiner (reference _encode_condition). Text at hidden width skips it,
     * with a loud warning: that is the legacy contract, not the model's. */
    float *text_embeds = malloc((size_t)seq * H3_HIDDEN * sizeof(float));
    if (!text_embeds) { fprintf(stderr, "OOM: text rows\n"); return 1; }
    if (text_dim == H3_TEXT_DIM) {
        if (conditioning_encode(text_raw, seq, text_embeds) != 0) {
            fprintf(stderr, "[H3] conditioning stage failed\n");
            return 1;
        }
        printf("[H3] Conditioning: projected %d -> %d, refined through 2 blocks\n", H3_TEXT_DIM,
               H3_HIDDEN);
    } else {
        fprintf(stderr, "[H3] WARNING text embeds are already hidden-width: skipping condition_proj "
                        "and token_refiner (legacy path, not parity)\n");
        memcpy(text_embeds, text_raw, (size_t)seq * H3_HIDDEN * sizeof(float));
    }
    free(text_raw);

    /* H3_DUMP_TEXT_ROWS=<path>: dump the conditioning rows so the refiner can be diffed between
     * runs without the DiT in the way. */
    {
        const char *dump = getenv("H3_DUMP_TEXT_ROWS");
        if (dump && *dump) {
            FILE *df = fopen(dump, "wb");
            if (df) {
                fwrite(&seq, 4, 1, df);
                fwrite(&text_dim, 4, 1, df);
                fwrite(text_embeds, sizeof(float), (size_t)seq * H3_HIDDEN, df);
                fclose(df);
                printf("[H3] conditioning rows -> %s\n", dump);
            }
        }
    }

    /* ---- geometry: the LATENT is the state ---------------------------------------------------
     * Token grid = (W/16/2, H/16/2) latent cells: the 2x2 latent patch becomes one 96-wide row.
     * The old loop used one token per 16 px and packed 5376-wide noise into token space, so it never
     * had a latent to step on. */
    const int latent_h = height / 16;
    const int latent_w = width / 16;
    const char *lt_env = getenv("H3_LATENT_T");
    int latent_t = (lt_env && atoi(lt_env) > 0) ? atoi(lt_env) : 13;
    if ((latent_h % H3_VIDEO_PATCH_H) || (latent_w % H3_VIDEO_PATCH_W) ||
        (latent_t % H3_VIDEO_PATCH_T)) {
        fprintf(stderr, "latent %dx%dx%d is not patched by %dx%dx%d\n", latent_t, latent_h, latent_w,
                H3_VIDEO_PATCH_T, H3_VIDEO_PATCH_H, H3_VIDEO_PATCH_W);
        return 2;
    }
    const int LT_TOK = latent_t / H3_VIDEO_PATCH_T;
    const int LH_TOK = latent_h / H3_VIDEO_PATCH_H;
    const int LW_TOK = latent_w / H3_VIDEO_PATCH_W;
    const int num_video = LT_TOK * LH_TOK * LW_TOK;
    /* Reference packing: [text | audio | video | pad]; audio rows are audio_t * audio_channel, and
     * for a take the audio frame count follows the latent's temporal length, stereo (2 channels).
     * The pad rows are dropped deliberately: cu_seqlens = [0, used, seq_len] makes the pad a separate
     * document, so real rows never attend to it and omitting it is exact. */
    const int num_audio = LT_TOK * 2;
    const int off_audio = seq;
    const int off_video = seq + num_audio;
    const int total_tokens = seq + num_audio + num_video;
    const size_t latent_n =
        (size_t)H3_LATENT_CH * (size_t)latent_t * (size_t)latent_h * (size_t)latent_w;
    printf("[H3] Latent %d x %d x %d -> %d video rows, %d tokens total\n", latent_t, latent_h,
           latent_w, num_video, total_tokens);
    /* Cross-modal routing (H3_ROUTE). Segments are the packing order: text | audio | video. */
    route_init();
    route_layout(seq, num_audio, num_video, 0);

    float *packed = calloc((size_t)total_tokens * H3_HIDDEN, sizeof(float));
    float *latent = malloc(latent_n * sizeof(float));
    float *rows96 = malloc((size_t)num_video * H3_VIDEO_PATCH * sizeof(float));
    float *x0_rows = malloc((size_t)num_video * H3_VIDEO_PATCH * sizeof(float));
    float *x0_latent = malloc(latent_n * sizeof(float));
    int *token_tags = malloc((size_t)total_tokens * sizeof(int));
    int *adaln_idx = malloc((size_t)total_tokens * sizeof(int));
    float *rot_cos = malloc((size_t)total_tokens * H3_ROPE_DIM * sizeof(float));
    float *rot_sin = malloc((size_t)total_tokens * H3_ROPE_DIM * sizeof(float));
    float *text_backup = malloc((size_t)seq * H3_HIDDEN * sizeof(float));
    float *x0_audio = malloc((size_t)num_audio * 32 * sizeof(float));   /* final layer's audio head */
    const int AUD = 32;                     /* audio_latents_dim */
    float *audio_lat = calloc((size_t)num_audio * AUD, sizeof(float));
    if (!packed || !latent || !rows96 || !x0_rows || !x0_latent || !token_tags || !adaln_idx ||
        !rot_cos || !rot_sin || !text_backup) {
        fprintf(stderr, "OOM allocating the run buffers\n");
        return 1;
    }

    /* Tags: video = 0, text = 1, audio = 2 (reference runtime/packing/sequences.py:84-87). The tag
     * selects the per-modality AdaLN slot (slot = t_idx*3 + tag) and the RoPE video mask, so the
     * order is load bearing. */
    for (int i = 0; i < total_tokens; i++)
        token_tags[i] = (i < off_audio) ? 1 : (i < off_video ? 2 : 0);
    for (int i = 0; i < total_tokens; i++) adaln_idx[i] = token_tags[i] < 0 ? 0 : token_tags[i];

    /* Conditioning rows are frozen: the reference re-assigns text rows from `text_states` on every
     * forward, so these rows are re-injected before each step instead of denoising themselves. */
    for (int i = 0; i < seq; i++)
        memcpy(packed + (size_t)i * H3_HIDDEN, text_embeds + (size_t)i * H3_HIDDEN,
               H3_HIDDEN * sizeof(float));
    memcpy(text_backup, packed, (size_t)seq * H3_HIDDEN * sizeof(float));

    /* H3_TEXT_ROWS=<file>: override the refined conditioning with [seq x 5376] rows from disk. This is
     * how the refiner's own error gets separated from the DiT blocks' error in a whole-model diff. */
    if (getenv("H3_TEXT_ROWS")) {
        FILE *ft = fopen(getenv("H3_TEXT_ROWS"), "rb");
        if (ft) {
            size_t want = (size_t)seq * H3_HIDDEN;
            size_t got = fread(text_backup, sizeof(float), want, ft);
            fclose(ft);
            memcpy(packed, text_backup, (size_t)seq * H3_HIDDEN * sizeof(float));
            printf("[H3] text rows overridden from %s (%zu of %zu)" NLE, getenv("H3_TEXT_ROWS"), got,
                   want);
        } else {
            fprintf(stderr, "[H3] cannot open %s" NLE, getenv("H3_TEXT_ROWS"));
        }
    }

    /* Audio rows: audio_patch_proj(32) + bias per row, like video_patch_proj. Without these rows the
     * video tokens are missing attention context -- the reference forward always has them. */
    if (!audio_lat || !x0_audio) { fprintf(stderr, "OOM allocating the audio buffers\n"); return 1; }
    {
        const char *ap = getenv("H3_AUDIO_LATENT");   /* optional raw f32 [num_audio * 32] */
        if (ap) {
            FILE *fa = fopen(ap, "rb");
            if (fa) {
                size_t got = fread(audio_lat, sizeof(float), (size_t)num_audio * AUD, fa);
                fclose(fa);
                if (got != (size_t)num_audio * AUD)
                    fprintf(stderr, "[H3] warning: %s has %zu of %d audio values\n", ap, got,
                            num_audio * AUD);
            } else {
                fprintf(stderr, "[H3] warning: cannot open %s, audio rows from zeros\n", ap);
            }
        }
        for (int r = 0; r < num_audio; r++) {
            float *row = packed + (size_t)(off_audio + r) * H3_HIDDEN;
            const float *a = audio_lat + (size_t)r * AUD;
            for (int o = 0; o < H3_HIDDEN; o++) {
                double acc = audio_patch_b[o];
                const float *w = audio_patch_w + (size_t)o * AUD;
                for (int j = 0; j < AUD; j++) acc += (double)w[j] * (double)a[j];
                row[o] = (float)acc;
            }
        }
        printf("[H3] Audio rows: %d x %d -> %d hidden rows (tag 2, slot 2)\n", num_audio, AUD,
               num_audio);
    }

    /* RoPE: the packed 3-axis layout when the take provides one, else the legacy token-index basis
     * (refused under H3_ROPE_PACKED=1). See wubumm_h3_rope.h. */
    const char *rope_env = getenv("H3_ROPE_PACKED");
    const int rope_required = rope_env && rope_env[0] && rope_env[0] != '0';
    const int rope_packed = wubumm_h3_rope_tables_from_dir(weights_dir, total_tokens, rot_cos,
                                                          rot_sin, rope_required);
    if (getenv("H3_DUMP_ROPE")) {
        char pth[600];
        snprintf(pth, sizeof(pth), "%scos.f32", getenv("H3_DUMP_ROPE"));
        FILE *fr = fopen(pth, "wb");
        if (fr) { fwrite(rot_cos, sizeof(float), (size_t)total_tokens * 96, fr); fclose(fr); }
        snprintf(pth, sizeof(pth), "%ssin.f32", getenv("H3_DUMP_ROPE"));
        fr = fopen(pth, "wb");
        if (fr) { fwrite(rot_sin, sizeof(float), (size_t)total_tokens * 96, fr); fclose(fr); }
        printf("[H3] rope tables dumped -> %s{cos,sin}.f32 (%d x 96)" NLE, getenv("H3_DUMP_ROPE"),
               total_tokens);
    }
    if (rope_packed < 0) {
        fprintf(stderr, "[H3] refusing to run on the legacy token-index rotary basis\n");
        return 1;
    }
    if (!rope_packed) {
        fprintf(stderr, "[H3] no packed positions in %s - legacy token-index RoPE (not parity)\n",
                weights_dir);
        for (int p = 0; p < total_tokens; p++)
            for (int d = 0; d < H3_ROPE_DIM / 2; d++) {
                float freq = 1.0f / powf(10000.0f, (float)(2 * d) / (float)H3_ROPE_DIM);
                float angle = (float)p * freq;
                rot_cos[p * H3_ROPE_DIM + d] = cosf(angle);
                rot_cos[p * H3_ROPE_DIM + d + H3_ROPE_DIM / 2] = cosf(angle);
                rot_sin[p * H3_ROPE_DIM + d] = sinf(angle);
                rot_sin[p * H3_ROPE_DIM + d + H3_ROPE_DIM / 2] = sinf(angle);
            }
    } else {
        printf("[H3] RoPE from the packed layout: %d rows\n", total_tokens);
    }

    /* ---- sigma schedule (reference sampler_core.shifted_sigma_schedule) ----------------------- */
    const char *shift_env = getenv("H3_SHIFT");
    const float shift = shift_env ? strtof(shift_env, NULL) : 12.0f;
    const char *pts_env = getenv("H3_SIGMA_POINTS");
    const int sigma_points = (pts_env && atoi(pts_env) > 1) ? atoi(pts_env) : num_steps + 1;
    float sigmas[WUBUMM_H3_MAX_SIGMAS];
    int nsig;
    char grid_name[32] = "shifted-linspace";
    /* pi-H3 students (minimax_h3_pi2step / pi4step, and every pdd/dmad LoRA trained against them)
     * were distilled on a specific grid: equal steps in unshifted time with a shorter final step,
     * then the flow shift. That is NOT the generic linspace -- for 2 steps it is 0.993767, 0.865340, 0
     * against the linspace's 1.0, 0.5, 0. Stepping a 2-step student on a 4-step linspace spends three
     * steps where it was never trained and then jumps to zero in one move: the take moves, but every
     * frame reinvents the scene. That is what "garbled movement" looks like from the sampler side.
     * H3_PI_STEPS=2|4 selects the trained grid (Wan2GP dwd.py: pi_h3_sigmas, PI_MAX_RAW_T, 0.6). */
    const char *pi_env = getenv("H3_PI_STEPS");
    const int pi_steps = (pi_env && atoi(pi_env) >= 2) ? atoi(pi_env) : 0;
    if (pi_steps) {
        if (pi_steps != 2 && pi_steps != 4) {
            fprintf(stderr, "[H3] H3_PI_STEPS=%d has no trained grid (only 2 and 4)\n", pi_steps);
            return 2;
        }
        const double first = (pi_steps == 2) ? 0.93 : 0.96;                       /* PI_MAX_RAW_T */
        const double last = first * 0.6 / ((double)(pi_steps - 1) + 0.6);         /* PI_FINAL_STEP_SCALE */
        for (int i = 0; i < pi_steps; i++) {
            const double raw = first + (last - first) * (double)i / (double)(pi_steps - 1);
            sigmas[i] = (float)((double)shift * raw / (1.0 + ((double)shift - 1.0) * raw));
        }
        sigmas[pi_steps] = 0.0f;
        nsig = pi_steps + 1;
        snprintf(grid_name, sizeof grid_name, "pi%d", pi_steps);
    } else {
        nsig = wubumm_h3_sigmas_shifted(sigma_points, shift, sigmas, WUBUMM_H3_MAX_SIGMAS);
    }
    if (nsig < 2) {
        fprintf(stderr, "bad sigma schedule (points=%d shift=%.3f)\n", sigma_points, shift);
        return 2;
    }
    printf("[H3] Sigmas (%s, shift=%.2f):", grid_name, shift);
    for (int i = 0; i < nsig; i++) printf(" %.6f", sigmas[i]);
    printf("\n");

    /* Optional: exact initial video rows. Feeding rows96 directly isolates the model math from the
     * latent <-> rows association order, which is tested separately. */
    float *init_rows = NULL;
    if (getenv("H3_INIT_ROWS96")) {
        FILE *fr = fopen(getenv("H3_INIT_ROWS96"), "rb");
        if (!fr) {
            fprintf(stderr, "[H3] cannot open %s\n", getenv("H3_INIT_ROWS96"));
            return 2;
        }
        init_rows = malloc((size_t)num_video * H3_VIDEO_PATCH * sizeof(float));
        const size_t want = (size_t)num_video * H3_VIDEO_PATCH;
        const size_t got = init_rows ? fread(init_rows, sizeof(float), want, fr) : 0;
        fclose(fr);
        if (got != want) {
            fprintf(stderr, "[H3] %s holds %zu of %zu rows96 values\n", getenv("H3_INIT_ROWS96"), got,
                    want);
            return 2;
        }
        printf("[H3] initial video rows: %d x %d from %s\n", num_video, H3_VIDEO_PATCH,
               getenv("H3_INIT_ROWS96"));
    }

    /* ---- noise ------------------------------------------------------------------------------- */
    unsigned seed = (getenv("H3_SEED") ? (unsigned)strtoul(getenv("H3_SEED"), NULL, 10) : 42u);
    srand(seed);
    for (size_t i = 0; i < latent_n; i++) latent[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    /* H3 denoises video and audio as ONE joint latent (`NestedTensor([video, audio])`), so the audio half
     * is noised at the same sigma and Euler-stepped in lockstep -- it is not a frozen context. Parity
     * keeps the historical zero-audio convention by default (the oracle was built that way); a real
     * generation must pass H3_AUDIO_INIT=noise. */
    const char *ainit = getenv("H3_AUDIO_INIT");
    if (ainit && ainit[0] == 'n')
        for (size_t i = 0; i < (size_t)num_audio * 32; i++)
            audio_lat[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    float *audio0 = malloc((size_t)num_audio * 32 * sizeof(float));   /* entry audio latent, for pinning */
    if (audio0) memcpy(audio0, audio_lat, (size_t)num_audio * 32 * sizeof(float));

    /* ---- V2V / partial-denoise entry -------------------------------------------------------------
     * The sampler is x_s = x0 + s*eps (Euler: x_{s2} = (s2/s1)*x_s1 + (1 - s2/s1)*x0), so entering the
     * schedule at sigma s0 means x_s0 = z0 + s0*eps. H3_START_STEP picks s0 out of the same shifted
     * schedule as a full run, H3_INIT_LATENT supplies z0 as raw [24, T, H, W] floats. Starting at step 0
     * with sigma 1.0 is a full generation conditioned on z0; starting later is the refine pass the whole
     * community uses for faces (see knowledge/wubumm/2026-12-02-h3-face-token-density.md). */
    int start_step = 0;
    if (getenv("H3_START_STEP")) {
        start_step = atoi(getenv("H3_START_STEP"));
        if (start_step < 0) start_step = 0;
        if (start_step > nsig - 2) start_step = nsig - 2;
    }
    float *init_lat = NULL;   /* z0, resident: the regen mask pins cells to it every step */
    if (getenv("H3_INIT_LATENT")) {
        float *z0 = (float *)malloc(latent_n * sizeof(float));
        FILE *fz = z0 ? fopen(getenv("H3_INIT_LATENT"), "rb") : NULL;
        size_t got = 0;
        if (fz) {
            /* our own saved latents start with a 4-int header [C, T, H, W]; accept bare floats too */
            int hdr[4] = {0, 0, 0, 0};
            const size_t hr = fread(hdr, sizeof(int), 4, fz);
            if (hr == 4 && hdr[0] == H3_LATENT_CH && hdr[1] == latent_t && hdr[2] == latent_h &&
                hdr[3] == latent_w)
                got = fread(z0, sizeof(float), latent_n, fz);
            else {
                rewind(fz);
                got = fread(z0, sizeof(float), latent_n, fz);
            }
            fclose(fz);
        }
        if (got != latent_n) {
            fprintf(stderr, "[H3] %s holds %zu of %zu latent values" NLE, getenv("H3_INIT_LATENT"), got,
                    latent_n);
            free(z0);
            return 2;
        }
        const float s0 = sigmas[start_step];
        for (size_t i = 0; i < latent_n; i++) latent[i] = z0[i] + s0 * latent[i];
        printf("[H3] partial denoise: %s at sigma %.5f (step %d of %d, %zu values)" NLE,
               getenv("H3_INIT_LATENT"), s0, start_step, nsig - 1, latent_n);
        init_lat = z0;
    }

    /* ---- regenerate mask ------------------------------------------------------------------------
     * One f32 per video token cell, [T][H][W] in token order (each cell is 32x32 px: 2x2 latents at
     * 16x). 1 = regenerate, 0 = pin. Pinned cells have the model's x0 replaced by z0 at every step, so
     * their trajectory is z0 + sigma*eps and they land on z0 exactly -- the same semantic ComfyUI gives
     * a nested denoise mask (`out = out*mask + latent_image*(1-mask)`), and the reason untouched regions
     * come back identical rather than similar. Needs H3_INIT_LATENT; a mask without z0 has nothing to
     * pin to. */
    float *vmask = NULL;
    if (getenv("H3_MASK")) {
        const size_t cells = (size_t)LT_TOK * (size_t)LH_TOK * (size_t)LW_TOK;
        if (!init_lat) {
            fprintf(stderr, "[H3] H3_MASK needs H3_INIT_LATENT (nothing to pin to)" NLE);
            return 2;
        }
        vmask = (float *)malloc(cells * sizeof(float));
        FILE *fm = vmask ? fopen(getenv("H3_MASK"), "rb") : NULL;
        const size_t gm = fm ? fread(vmask, sizeof(float), cells, fm) : 0;
        if (fm) fclose(fm);
        if (gm != cells) {
            fprintf(stderr, "[H3] %s holds %zu of %zu mask cells" NLE, getenv("H3_MASK"), gm, cells);
            free(vmask);
            vmask = NULL;
            return 2;
        }
        size_t live = 0;
        for (size_t i = 0; i < cells; i++) if (vmask[i] >= 0.5f) live++;
        printf("[H3] regen mask: %zu of %zu token cells live (%.1f%%), %zu pinned" NLE, live, cells,
               100.0 * (double)live / (double)cells, cells - live);
    }

    /* ---- denoise ----------------------------------------------------------------------------- */
    float temb[H3_TE_DIM];
    const clock_t t0 = clock();
    for (int step = start_step; step + 1 < nsig; step++) {
        const float sigma = sigmas[step], sigma_next = sigmas[step + 1];
        wubumm_h3_t_embed(adaln_table, H3_ADALN_GRID, H3_TE_DIM, sigma, temb);

        /* latent -> rows96 (reference patchify: row = (t, h, w), element = (c, pt, ph, pw)) */
        for (int tt = 0; tt < LT_TOK; tt++)
            for (int th = 0; th < LH_TOK; th++)
                for (int tw = 0; tw < LW_TOK; tw++) {
                    const int r = (tt * LH_TOK + th) * LW_TOK + tw;
                    float *row = rows96 + (size_t)r * H3_VIDEO_PATCH;
                    for (int c = 0; c < H3_LATENT_CH; c++)
                        for (int p = 0; p < H3_VIDEO_PATCH_H; p++)
                            for (int q = 0; q < H3_VIDEO_PATCH_W; q++) {
                                const size_t src =
                                    (((size_t)c * latent_t + tt) * latent_h +
                                     (th * H3_VIDEO_PATCH_H + p)) * latent_w +
                                    (tw * H3_VIDEO_PATCH_W + q);
                                row[((c * H3_VIDEO_PATCH_T) * H3_VIDEO_PATCH_H + p) *
                                        H3_VIDEO_PATCH_W + q] = latent[src];
                            }
                }

        if (init_rows && step == 0) memcpy(rows96, init_rows, (size_t)num_video * H3_VIDEO_PATCH * sizeof(float));

        /* audio latent -> audio rows, once per step. This mirrors the video patchify above; without it
         * every step after the first conditioned on the step-0 audio embedding. */
        for (int r = 0; r < num_audio; r++) {
            float *row = packed + (size_t)(off_audio + r) * H3_HIDDEN;
            const float *a = audio_lat + (size_t)r * 32;
            for (int o = 0; o < H3_HIDDEN; o++) {
                double acc = audio_patch_b[o];
                const float *w = audio_patch_w + (size_t)o * 32;
                for (int j = 0; j < 32; j++) acc += (double)w[j] * (double)a[j];
                row[o] = (float)acc;
            }
        }

        /* rows96 -> hidden for the video rows; the text rows come from the frozen snapshot. */
        for (int r = 0; r < num_video; r++) {
            float *y = packed + (size_t)(off_video + r) * H3_HIDDEN;
            const float *x = rows96 + (size_t)r * H3_VIDEO_PATCH;
            for (int o = 0; o < H3_HIDDEN; o++) {
                const float *w = video_patch_w + (size_t)o * H3_VIDEO_PATCH;
                float acc = video_patch_b[o];
                for (int kk = 0; kk < H3_VIDEO_PATCH; kk++) acc += w[kk] * x[kk];
                y[o] = acc;
            }
        }
        memcpy(packed, text_backup, (size_t)seq * H3_HIDDEN * sizeof(float));

        if (getenv("H3_DUMP_EMBED") && step == 0) {
            FILE *fe = fopen(getenv("H3_DUMP_EMBED"), "wb");
            if (fe) {
                fwrite(packed, sizeof(float), (size_t)total_tokens * H3_HIDDEN, fe);
                fclose(fe);
                printf("[H3] packed embedding dumped -> %s (%d x %d)" NLE, getenv("H3_DUMP_EMBED"),
                       total_tokens, H3_HIDDEN);
            }
        }

        printf("  step %d/%d sigma=%.5f: ", step + 1, nsig - 1, sigma);
        fflush(stdout);
        const char *maxbl_env = getenv("H3_MAX_BLOCKS");
        const int max_bl = maxbl_env ? atoi(maxbl_env) : H3_LAYERS;
        for (int bl = 0; bl < H3_LAYERS && bl < max_bl; bl++) {
            forward_block(&blocks[bl], packed, total_tokens, temb, adaln_idx, rot_cos, rot_sin);
            if (bl % 10 == 0) { printf("%d ", bl); fflush(stdout); }
            /* H3_DUMP_BLOCKS=<prefix> writes <prefix><bl>.f32 after every block;
             * H3_DUMP_BLOCK=<path>:<n> writes the state after block n only. Bisecting against the
             * reference oracle's per-block hook is how a whole-model gap gets localised. */
            {
                const char *pre = getenv("H3_DUMP_BLOCKS");
                const char *one = getenv("H3_DUMP_BLOCK");
                if (pre) {
                    char pth[600];
                    snprintf(pth, sizeof(pth), "%s%d.f32", pre, bl);
                    FILE *fb = fopen(pth, "wb");
                    if (fb) {
                        fwrite(packed, sizeof(float), (size_t)total_tokens * H3_HIDDEN, fb);
                        fclose(fb);
                    }
                } else if (one) {
                    static int db_parsed = 0, db_n = -1;
                    static char db_path[512];
                    if (!db_parsed) {
                        const char *colon = strrchr(one, ':');
                        if (colon && (size_t)(colon - one) < sizeof(db_path)) {
                            memcpy(db_path, one, (size_t)(colon - one));
                            db_path[colon - one] = 0;
                            db_n = atoi(colon + 1);
                        }
                        db_parsed = 1;
                    }
                    if (bl == db_n) {
                        FILE *fb = fopen(db_path, "wb");
                        if (fb) {
                            fwrite(packed, sizeof(float), (size_t)total_tokens * H3_HIDDEN, fb);
                            fclose(fb);
                            printf("[H3] block %d state dumped -> %s (%d x %d)\n", bl, db_path,
                                   total_tokens, H3_HIDDEN);
                        }
                    }
                }
            }
        }

        /* Final layer: normed = RMSNorm(h)*(1 + scale) + shift, with shift/scale from the final
         * layer's own AdaLN projection (reference MiniMaxH3FinalLayer.forward: `shift, scale =
         * self.adaln_proj(timestep_embedding)`, expand_ratio=2, modality_count=1). Applying only
         * norm(h)*final_norm_w -- what this path used to do -- drops a timestep-dependent affine that
         * is 10752 weights wide; it is not an optional detail. */
        {
            static float fshift[H3_HIDDEN], fscale[H3_HIDDEN];
            for (int i = 0; i < H3_HIDDEN; i++) {
                double a = final_adaln_b[i], b = final_adaln_b[H3_HIDDEN + i];
                const float *wa = final_adaln_w + (size_t)i * H3_TE_DIM;
                const float *wb = final_adaln_w + (size_t)(H3_HIDDEN + i) * H3_TE_DIM;
                for (int j = 0; j < H3_TE_DIM; j++) { a += wa[j] * temb[j]; b += wb[j] * temb[j]; }
                fshift[i] = (float)a;
                fscale[i] = (float)b;
            }
            static float fnorm[H3_HIDDEN];
            for (int r = 0; r < num_video; r++) {
                const float *hrow = packed + (size_t)(off_video + r) * H3_HIDDEN;
                double ss = 0.0;
                for (int j = 0; j < H3_HIDDEN; j++) ss += (double)hrow[j] * hrow[j];
                const float inv = (float)(1.0 / sqrt(ss / H3_HIDDEN + 1e-5));
                for (int j = 0; j < H3_HIDDEN; j++)
                    fnorm[j] = hrow[j] * inv * final_norm_w[j] * (1.0f + fscale[j]) + fshift[j];
                float *out = x0_rows + (size_t)r * H3_VIDEO_PATCH;
                for (int o = 0; o < H3_VIDEO_PATCH; o++) {
                    const float *w = final_video_w + (size_t)o * H3_HIDDEN;
                    double acc = final_video_b[o];
                    for (int j = 0; j < H3_HIDDEN; j++) acc += (double)fnorm[j] * w[j];
                    out[o] = (float)acc;
                }
            }
            /* Audio head: the reference final layer is `video_out(h), audio_out(h)` over the SAME
             * normed+modulated hidden state (there is one modality for the final layer, so the audio
             * rows take the identical shift/scale). Without this the audio rows only ever served as
             * attention context and have no prediction to verify. */
            for (int r = 0; r < num_audio; r++) {
                const float *hrow = packed + (size_t)(off_audio + r) * H3_HIDDEN;
                double ss = 0.0;
                for (int j = 0; j < H3_HIDDEN; j++) ss += (double)hrow[j] * hrow[j];
                const float inv = (float)(1.0 / sqrt(ss / H3_HIDDEN + 1e-5));
                for (int j = 0; j < H3_HIDDEN; j++)
                    fnorm[j] = hrow[j] * inv * final_norm_w[j] * (1.0f + fscale[j]) + fshift[j];
                float *out = x0_audio + (size_t)r * 32;
                for (int o = 0; o < 32; o++) {
                    const float *w = final_audio_w + (size_t)o * H3_HIDDEN;
                    double acc = final_audio_b[o];
                    for (int j = 0; j < H3_HIDDEN; j++) acc += (double)fnorm[j] * w[j];
                    out[o] = (float)acc;
                }
            }
        }

        if (getenv("H3_DUMP_AUDIO")) {
            FILE *fa = fopen(getenv("H3_DUMP_AUDIO"), "wb");
            if (fa) {
                fwrite(x0_audio, sizeof(float), (size_t)num_audio * 32, fa);
                fclose(fa);
                printf("[H3] audio x0 dumped -> %s (%d x 32)" NLE, getenv("H3_DUMP_AUDIO"), num_audio);
            }
        }

        if (getenv("H3_DUMP_X0")) {
            FILE *fx = fopen(getenv("H3_DUMP_X0"), "wb");
            if (fx) {
                fwrite(x0_rows, sizeof(float), (size_t)num_video * H3_VIDEO_PATCH, fx);
                fclose(fx);
                printf("[H3] x0 rows dumped -> %s (%d x %d)\n", getenv("H3_DUMP_X0"), num_video,
                       H3_VIDEO_PATCH);
            }
        }

        /* Audio Euler step, in lockstep with the video above. H3_AUDIO_MASK=0 pins the audio half to its
         * entry latent: the engine-side form of the nested denoise mask [zeros(video), ones(audio)] the
         * Comfy nodes use to re-roll sound against a fixed picture (845 s full gen vs 360 s audio-only
         * re-roll on their 3090). */
        {
            const char *am = getenv("H3_AUDIO_MASK");
            if (am && atof(am) < 0.5f && audio0)
                memcpy(x0_audio, audio0, (size_t)num_audio * 32 * sizeof(float));
            wubumm_h3_euler_step(audio_lat, x0_audio, sigma, sigma_next, (size_t)num_audio * 32);
        }

        /* unpatchify x0, then one Euler step in latent space:
         *   ratio = sigma_next/sigma;  latent = ratio*latent + (1-ratio)*x0 */
        for (int tt = 0; tt < LT_TOK; tt++)
            for (int th = 0; th < LH_TOK; th++)
                for (int tw = 0; tw < LW_TOK; tw++) {
                    const int r = (tt * LH_TOK + th) * LW_TOK + tw;
                    const float *row = x0_rows + (size_t)r * H3_VIDEO_PATCH;
                    for (int c = 0; c < H3_LATENT_CH; c++)
                        for (int p = 0; p < H3_VIDEO_PATCH_H; p++)
                            for (int q = 0; q < H3_VIDEO_PATCH_W; q++) {
                                const size_t dst =
                                    (((size_t)c * latent_t + tt) * latent_h +
                                     (th * H3_VIDEO_PATCH_H + p)) * latent_w +
                                    (tw * H3_VIDEO_PATCH_W + q);
                                x0_latent[dst] =
                                    row[((c * H3_VIDEO_PATCH_T) * H3_VIDEO_PATCH_H + p) *
                                            H3_VIDEO_PATCH_W + q];
                                if (vmask && vmask[r] < 0.5f) x0_latent[dst] = init_lat[dst];
                            }
                }
        if (wubumm_h3_euler_step(latent, x0_latent, sigma, sigma_next, latent_n) != 0) {
            fprintf(stderr, "euler step refused (sigma=%.5f -> %.5f)\n", sigma, sigma_next);
            return 1;
        }
        printf("ok\n");
        fflush(stdout);
    }
    printf("[H3] Denoising done in %.1f s\n", (double)(clock() - t0) / CLOCKS_PER_SEC);

    /* ---- save latent [24, T, H, W] ----------------------------------------------------------- */
    f = fopen(output_path, "wb");
    if (!f) { perror("output"); return 1; }
    int out_hdr[4] = {H3_LATENT_CH, latent_t, latent_h, latent_w};
    fwrite(out_hdr, sizeof(int), 4, f);
    fwrite(latent, sizeof(float), latent_n, f);
    fclose(f);
    printf("[H3] Saved %s (%d x %d x %d x %d)\n", output_path, H3_LATENT_CH, latent_t, latent_h,
           latent_w);

    free(packed); free(token_tags); free(adaln_idx); free(text_backup);
    free(rot_cos); free(rot_sin); free(text_embeds);
    if (getenv("H3_DUMP_AUDIO_LAT")) {
        FILE *fq = fopen(getenv("H3_DUMP_AUDIO_LAT"), "wb");
        if (fq) {
            fwrite(audio_lat, sizeof(float), (size_t)num_audio * 32, fq);
            fclose(fq);
            printf("[H3] audio latent dumped -> %s (%d x 32)" NLE, getenv("H3_DUMP_AUDIO_LAT"), num_audio);
        }
    }
    free(latent); free(rows96); free(x0_rows); free(x0_latent);
    return 0;
}
