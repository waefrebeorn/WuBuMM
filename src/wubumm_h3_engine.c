/* wubumm_h3_engine.c — Full H3 denoising engine with text conditioning
 * Loads INT8 quantized weights from build/h3_q8_weights/
 * Accepts pre-conditioned text embeddings
 * Runs flow matching denoising loop
 * Outputs video latents for VAE decode
 *
 * Build: cl /O2 /std:c11 /Fe:build\wubumm_h3_engine.exe src\wubumm_h3_engine.c src\wubumm_h3block_q8.c /link /out:build\wubumm_h3_engine.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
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
/* Latent round trip: rows96 -> hidden (video_patch_proj) and the AdaLN timestep curve. */
static float *video_patch_w, *video_patch_b, *adaln_table;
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
static void forward_block(h3_block_t *b, float *x, int seq,
                          const float *temb, const int *adaln_idx,
                          const float *rot_cos, const float *rot_sin) {
    int H = H3_HIDDEN, IH = H3_INNER, HD = H3_HEAD_DIM, FD = H3_FFN;
    int heads = H3_HEADS;

    /* AdaLN: project the timestep vector -> 6 * MOD * H params.
     *
     * The checkpoint is a CURVE-TABLE build (`adaln_t_table [1025,8]`, `adaln_proj [18H,8]`), and per
     * reference/ComfyUI-RH-MiniMax-H3 runtime/adaln_curve.py the curve table already contains
     * silu(time_embedder(t)) -- the low-rank form replaces the embedder AND its activation, so
     * `apply_silu = not config.use_adaln_curves` == False here. Applying silu again (as this code
     * used to) feeds adaln_proj a vector it was never trained on. */
    const float *te_in = temb;

    float *adaln = (float*)malloc(6 * 3 * H * sizeof(float));
    int nparams = 6 * 3 * H;
    for (int i = 0; i < nparams; i++) {
        double acc = b->ada_b[i];
        const float *wrow = b->ada_w + (size_t)i * H3_TE_DIM;
        for (int j = 0; j < H3_TE_DIM; j++) acc += wrow[j] * te_in[j];
        adaln[i] = (float)acc;
    }

    float *res = (float*)malloc((size_t)seq * H * sizeof(float));
    float *norm_x = (float*)malloc((size_t)seq * H * sizeof(float));
    float *q_buf = (float*)malloc((size_t)seq * IH * sizeof(float));
    float *k_buf = (float*)malloc((size_t)seq * IH * sizeof(float));
    float *v_buf = (float*)malloc((size_t)seq * IH * sizeof(float));
    float *attn_out = (float*)calloc((size_t)seq * IH, sizeof(float));
    float *ff_tmp = (float*)malloc((size_t)seq * FD * sizeof(float));
    float *xrot = convrot_on ? (float*)malloc((size_t)FD * sizeof(float)) : NULL;
    if (convrot_on && !xrot) { fprintf(stderr, "OOM: convrot scratch"); return; }

    memcpy(res, x, (size_t)seq * H * sizeof(float));

    /* Attention branch: AdaLN -> QKV proj -> attention -> gate -> residual */
    for (int s = 0; s < seq; s++) {
        int idx = adaln_idx[s];
        const float *smsa = adaln + (size_t)idx * 6 * H;
        float *xi = x + (size_t)s * H;
        float *xn = norm_x;

        /* AdaLN: xn = RMSNorm(x) * (1 + scale) + shift */
        double ss = 0;
        for (int i = 0; i < H; i++) ss += (double)xi[i] * xi[i];
        float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
        for (int i = 0; i < H; i++)
            xn[i] = xi[i] * inv * (1.0f + smsa[H + i]) + smsa[i];

        /* QKV projections (one rotation shared by all three: same contraction length) */
        const float *xq = xn;
        if (convrot_on) { wubumm_h3_convrot_rotate_into(xn, xrot, H); xq = xrot; }
        gemv_i8(b->q_q, b->rs_q, xq, q_buf + (size_t)s * IH, IH, H);
        gemv_i8(b->q_k, b->rs_k, xq, k_buf + (size_t)s * IH, IH, H);
        gemv_i8(b->q_v, b->rs_v, xq, v_buf + (size_t)s * IH, IH, H);
    }

    /* Per-head: reshape, QK norm, RoPE, attention */
    int qpkv = H3_HEADS / 8;
    for (int h = 0; h < H3_HEADS; h++) {
        float *qh = (float*)malloc((size_t)seq * HD * sizeof(float));
        float *kh = (float*)malloc((size_t)seq * HD * sizeof(float));
        float *vh = (float*)malloc((size_t)seq * HD * sizeof(float));
        float *oh = (float*)malloc((size_t)seq * HD * sizeof(float));
        float *scores = (float*)malloc((size_t)seq * seq * sizeof(float));

        int kv_head = h / qpkv;
        for (int s = 0; s < seq; s++) {
            memcpy(qh + (size_t)s * HD, q_buf + (size_t)s * IH + h * HD, HD * sizeof(float));
            memcpy(kh + (size_t)s * HD, k_buf + (size_t)s * IH + kv_head * HD, HD * sizeof(float));
            memcpy(vh + (size_t)s * HD, v_buf + (size_t)s * IH + kv_head * HD, HD * sizeof(float));
        }

        /* QK norm */
        for (int s = 0; s < seq; s++) {
            float *qrow = qh + (size_t)s * HD;
            float *krow = kh + (size_t)s * HD;
            double qss = 0, kss = 0;
            for (int d = 0; d < HD; d++) { qss += (double)qrow[d]*qrow[d]; kss += (double)krow[d]*krow[d]; }
            float qinv = (float)(1.0/sqrt(qss/HD+1e-5));
            float kinv = (float)(1.0/sqrt(kss/HD+1e-5));
            for (int d = 0; d < HD; d++) { qrow[d] = qrow[d]*qinv*b->nq_w[d]; krow[d] = krow[d]*kinv*b->nk_w[d]; }
        }

        /* RoPE */
        for (int s = 0; s < seq; s++) {
            float *qrow = qh + (size_t)s * HD;
            float *krow = kh + (size_t)s * HD;
            for (int d = 0; d < HD/2; d++) {
                float cr = rot_cos[s * H3_ROPE_DIM + d];
                float sn = rot_sin[s * H3_ROPE_DIM + d];
                float q0 = qrow[d], q1 = qrow[d + HD/2];
                qrow[d] = q0*cr - q1*sn; qrow[d + HD/2] = q0*sn + q1*cr;
                float k0 = krow[d], k1 = krow[d + HD/2];
                krow[d] = k0*cr - k1*sn; krow[d + HD/2] = k0*sn + k1*cr;
            }
        }

        /* Attention */
        float sc = 1.0f / sqrtf((float)HD);
        for (int i = 0; i < seq; i++) {
            for (int j = 0; j <= i; j++) {
                double dot = 0;
                for (int d = 0; d < HD; d++) dot += (double)qh[i*HD+d] * kh[j*HD+d];
                scores[i*seq+j] = (float)dot * sc;
            }
            for (int j = i+1; j < seq; j++) scores[i*seq+j] = -1e9f;
            float mx = scores[i*seq];
            for (int j = 1; j <= i; j++) if (scores[i*seq+j] > mx) mx = scores[i*seq+j];
            float sum = 0;
            for (int j = 0; j <= i; j++) { scores[i*seq+j] = expf(scores[i*seq+j]-mx); sum += scores[i*seq+j]; }
            float inv_sum = 1.0f / sum;
            for (int j = 0; j <= i; j++) scores[i*seq+j] *= inv_sum;
            memset(oh + i*HD, 0, HD * sizeof(float));
            for (int j = 0; j <= i; j++) {
                float w = scores[i*seq+j];
                for (int d = 0; d < HD; d++) oh[i*HD+d] += w * vh[j*HD+d];
            }
        }

        /* Gate + write to attn_out */
        for (int s = 0; s < seq; s++) {
            int idx = adaln_idx[s];
            float gate = adaln[idx * 6 * H + 2 * H];  /* gate_msa */
            for (int d = 0; d < HD; d++)
                attn_out[s * IH + h * HD + d] += gate * oh[s * HD + d];
        }

        free(qh); free(kh); free(vh); free(oh); free(scores);
    }

    /* Output projection: attn_out [seq, IH] -> [seq, H] -> residual */
    for (int s = 0; s < seq; s++) {
        const float *xo = attn_out + (size_t)s * IH;
        if (convrot_on) { wubumm_h3_convrot_rotate_into(xo, xrot, IH); xo = xrot; }
        gemv_i8(b->q_out, b->rs_out, xo, norm_x + (size_t)s * H, H, IH);
        for (int i = 0; i < H; i++) x[s * H + i] += norm_x[s * H + i];
    }

    /* FFN branch */
    for (int s = 0; s < seq; s++) {
        int idx = adaln_idx[s];
        const float *smlp = adaln + (size_t)idx * 6 * H + 3 * H;
        float *xi = x + (size_t)s * H;
        float *xn = norm_x;

        /* AdaLN */
        double ss = 0;
        for (int i = 0; i < H; i++) ss += (double)xi[i] * xi[i];
        float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
        for (int i = 0; i < H; i++)
            xn[i] = xi[i] * inv * (1.0f + smlp[H + i]) + smlp[i];

        /* ff1 + ffg */
        float *gate_up = (float*)malloc((size_t)FD * 2 * sizeof(float));
        const float *xf = xn;
        if (convrot_on) { wubumm_h3_convrot_rotate_into(xn, xrot, H); xf = xrot; }
        gemv_i8(b->q_ff1, b->rs_ff1, xf, gate_up, FD, H);
        gemv_i8(b->q_ffg, b->rs_ffg, xf, gate_up + FD, FD, H);
        for (int i = 0; i < FD; i++) gate_up[i] = silu(gate_up[i]) * gate_up[FD + i];

        /* ff2 */
        const float *xg = gate_up;
        if (convrot_on) { wubumm_h3_convrot_rotate_into(gate_up, xrot, FD); xg = xrot; }
        gemv_i8(b->q_ff2, b->rs_ff2, xg, xn, H, FD);
        free(gate_up);

        /* Gate + residual */
        float gate = adaln[idx * 6 * H + 5 * H];  /* gate_mlp */
        for (int i = 0; i < H; i++) xi[i] += gate * xn[i];
    }

    free(xrot);
    free(adaln); free(res); free(norm_x);
    free(q_buf); free(k_buf); free(v_buf);
    free(attn_out); free(ff_tmp);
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

    initialized = 1;
    printf("[H3] Engine ready\n");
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
        text_dim != H3_HIDDEN) {
        fprintf(stderr, "text_embeds: expected [int32 seq][int32 %d][f32 seq*%d], got %d x %d\n",
                H3_HIDDEN, H3_HIDDEN, seq, text_dim);
        fclose(f);
        return 1;
    }
    float *text_embeds = malloc((size_t)seq * H3_HIDDEN * sizeof(float));
    if (!text_embeds ||
        fread(text_embeds, sizeof(float), (size_t)seq * H3_HIDDEN, f) != (size_t)seq * H3_HIDDEN) {
        fprintf(stderr, "text_embeds: short read\n");
        fclose(f);
        return 1;
    }
    fclose(f);
    printf("[H3] Text: %d tokens x %d\n", seq, text_dim);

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
    const int total_tokens = seq + num_video;
    const size_t latent_n =
        (size_t)H3_LATENT_CH * (size_t)latent_t * (size_t)latent_h * (size_t)latent_w;
    printf("[H3] Latent %d x %d x %d -> %d video rows, %d tokens total\n", latent_t, latent_h,
           latent_w, num_video, total_tokens);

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
    if (!packed || !latent || !rows96 || !x0_rows || !x0_latent || !token_tags || !adaln_idx ||
        !rot_cos || !rot_sin || !text_backup) {
        fprintf(stderr, "OOM allocating the run buffers\n");
        return 1;
    }

    /* Tags: video = 0, text = 1, audio = 2 (reference runtime/packing/sequences.py:84-87). The tag
     * selects the per-modality AdaLN slot (slot = t_idx*3 + tag) and the RoPE video mask, so the
     * order is load bearing. */
    for (int i = 0; i < total_tokens; i++) token_tags[i] = (i < seq) ? 1 : 0;
    for (int i = 0; i < total_tokens; i++) adaln_idx[i] = token_tags[i] < 0 ? 0 : token_tags[i];

    /* Conditioning rows are frozen: the reference re-assigns text rows from `text_states` on every
     * forward, so these rows are re-injected before each step instead of denoising themselves. */
    for (int i = 0; i < seq; i++)
        memcpy(packed + (size_t)i * H3_HIDDEN, text_embeds + (size_t)i * H3_HIDDEN,
               H3_HIDDEN * sizeof(float));
    memcpy(text_backup, packed, (size_t)seq * H3_HIDDEN * sizeof(float));

    /* RoPE: the packed 3-axis layout when the take provides one, else the legacy token-index basis
     * (refused under H3_ROPE_PACKED=1). See wubumm_h3_rope.h. */
    const char *rope_env = getenv("H3_ROPE_PACKED");
    const int rope_required = rope_env && rope_env[0] && rope_env[0] != '0';
    const int rope_packed = wubumm_h3_rope_tables_from_dir(weights_dir, total_tokens, rot_cos,
                                                          rot_sin, rope_required);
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
    int nsig = wubumm_h3_sigmas_shifted(sigma_points, shift, sigmas, WUBUMM_H3_MAX_SIGMAS);
    if (nsig < 2) {
        fprintf(stderr, "bad sigma schedule (points=%d shift=%.3f)\n", sigma_points, shift);
        return 2;
    }
    printf("[H3] Sigmas (points=%d, shift=%.2f):", sigma_points, shift);
    for (int i = 0; i < nsig; i++) printf(" %.4f", sigmas[i]);
    printf("\n");

    /* ---- noise ------------------------------------------------------------------------------- */
    unsigned seed = (getenv("H3_SEED") ? (unsigned)strtoul(getenv("H3_SEED"), NULL, 10) : 42u);
    srand(seed);
    for (size_t i = 0; i < latent_n; i++) latent[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    /* ---- denoise ----------------------------------------------------------------------------- */
    float temb[H3_TE_DIM];
    const clock_t t0 = clock();
    for (int step = 0; step + 1 < nsig; step++) {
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

        /* rows96 -> hidden for the video rows; the text rows come from the frozen snapshot. */
        for (int r = 0; r < num_video; r++) {
            float *y = packed + (size_t)(seq + r) * H3_HIDDEN;
            const float *x = rows96 + (size_t)r * H3_VIDEO_PATCH;
            for (int o = 0; o < H3_HIDDEN; o++) {
                const float *w = video_patch_w + (size_t)o * H3_VIDEO_PATCH;
                float acc = video_patch_b[o];
                for (int kk = 0; kk < H3_VIDEO_PATCH; kk++) acc += w[kk] * x[kk];
                y[o] = acc;
            }
        }
        memcpy(packed, text_backup, (size_t)seq * H3_HIDDEN * sizeof(float));

        printf("  step %d/%d sigma=%.5f: ", step + 1, nsig - 1, sigma);
        fflush(stdout);
        for (int bl = 0; bl < H3_LAYERS; bl++) {
            forward_block(&blocks[bl], packed, total_tokens, temb, adaln_idx, rot_cos, rot_sin);
            if (bl % 10 == 0) { printf("%d ", bl); fflush(stdout); }
        }

        /* final layer: RMSNorm + 96-wide video head, per video row */
        for (int r = 0; r < num_video; r++) {
            const float *hrow = packed + (size_t)(seq + r) * H3_HIDDEN;
            double ss = 0.0;
            for (int j = 0; j < H3_HIDDEN; j++) ss += (double)hrow[j] * hrow[j];
            const float inv = (float)(1.0 / sqrt(ss / H3_HIDDEN + 1e-5));
            float *out = x0_rows + (size_t)r * H3_VIDEO_PATCH;
            for (int o = 0; o < H3_VIDEO_PATCH; o++) {
                const float *w = final_video_w + (size_t)o * H3_HIDDEN;
                double acc = final_video_b[o];
                for (int j = 0; j < H3_HIDDEN; j++)
                    acc += (double)(hrow[j] * inv * final_norm_w[j]) * w[j];
                out[o] = (float)acc;
            }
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
    free(latent); free(rows96); free(x0_rows); free(x0_latent);
    return 0;
}
