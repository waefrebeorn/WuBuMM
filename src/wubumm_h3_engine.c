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

#define H3_HIDDEN     5376
#define H3_HEADS      56
#define H3_HEAD_DIM   128
#define H3_INNER      (H3_HEADS * H3_HEAD_DIM)  /* 7168 */
#define H3_FFN        14336
#define H3_LAYERS     50
#define H3_TE_DIM     8
#define H3_ROPE_DIM   96  /* 2 * 3 * 16 */
#define H3_VIDEO_PATCH 96  /* 24 * 1 * 2 * 2 */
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

    /* AdaLN: project SiLU(temb) -> 6 * MOD * H params */
    float silu_temb[H3_TE_DIM];
    for (int i = 0; i < H3_TE_DIM; i++) silu_temb[i] = temb[i] / (1.0f + expf(-temb[i]));

    float *adaln = (float*)malloc(6 * 3 * H * sizeof(float));
    int nparams = 6 * 3 * H;
    for (int i = 0; i < nparams; i++) {
        double acc = b->ada_b[i];
        const float *wrow = b->ada_w + (size_t)i * H3_TE_DIM;
        for (int j = 0; j < H3_TE_DIM; j++) acc += wrow[j] * silu_temb[j];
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
        fprintf(stderr, "Usage: %s <text_embeds.f32> <output_latents.f32> [num_steps] [height] [width]\n", argv[0]);
        return 1;
    }

    const char *text_path = argv[1];
    const char *output_path = argv[2];
    int num_steps = (argc > 3) ? atoi(argv[3]) : 4;
    int height = (argc > 4) ? atoi(argv[4]) : 480;
    int width = (argc > 5) ? atoi(argv[5]) : 832;
    /* Validate the geometry instead of trusting it: the latent grid is one token per 16 px per axis, so a size that
     * is not a whole multiple of 16 silently truncates the grid (the same class of mismatch that made --h/--w fail
     * three stages downstream in h3_take). */
    if (height <= 0 || width <= 0 || (height % 16) || (width % 16)) {
        fprintf(stderr,
                "wubumm_h3_engine: %dx%d is not a whole token grid; width and height must both be multiples of 16\n",
                width, height);
        return 2;
    }

    /* Init engine */
    if (h3_init(NULL) != 0) return 1;

    /* Load text embeddings [seq, 5376] */
    FILE *f = fopen(text_path, "rb");
    if (!f) { perror("text_embeds"); return 1; }
    int seq, text_dim;
    fread(&seq, 4, 1, f);
    fread(&text_dim, 4, 1, f);
    float *text_embeds = malloc((size_t)seq * text_dim * sizeof(float));
    fread(text_embeds, sizeof(float), (size_t)seq * text_dim, f);
    fclose(f);
    printf("[H3] Text: %d tokens x %d\n", seq, text_dim);

    /* Compute latent dimensions */
    int latent_h = height / 16;
    int latent_w = width / 16;
    int latent_t = 13;  /* ~5 seconds at 24fps with patch_t=1 */
    int num_video = latent_h * latent_w * latent_t;
    int total_tokens = seq + num_video;

    printf("[H3] Latent: %dx%dx%d = %d video tokens\n", latent_t, latent_h, latent_w, num_video);
    printf("[H3] Total tokens: %d\n", total_tokens);

    /* Allocate packed sequence [total_tokens, H3_HIDDEN] */
    float *packed = calloc((size_t)total_tokens * H3_HIDDEN, sizeof(float));

    /* Scatter text embeddings at the beginning */
    for (int i = 0; i < seq; i++)
        memcpy(packed + (size_t)i * H3_HIDDEN, text_embeds + (size_t)i * text_dim, H3_HIDDEN * sizeof(float));
    free(text_embeds);

    /* Snapshot the conditioning rows.
     *
     * `packed` is one persistent buffer that forward_block mutates in place for EVERY token row, and
     * the Euler update below runs over the whole buffer. Without re-injection the text rows denoise
     * themselves: they accumulate the model's own output instead of staying the frozen conditioning.
     * Measured on the sibling path (h3vk2_safetensors_v2.c) as text rms 2.2283 -> 6930.69 by step 1,
     * while audio and video stayed healthy -- a 3500x blow-up confined to the conditioning rows, which
     * is what turned 768p renders into confetti. The reference cannot exhibit this because
     * comfy/ldm/minimax/model.py _embed_and_pack() allocates a fresh packed tensor on every forward
     * and re-assigns the text rows from `text_states` each call. Re-inject from this snapshot at the
     * top of every step so this path matches that. */
    float *text_backup = malloc((size_t)seq * H3_HIDDEN * sizeof(float));
    if (!text_backup) { fprintf(stderr, "OOM: text_backup\n"); return 1; }
    memcpy(text_backup, packed, (size_t)seq * H3_HIDDEN * sizeof(float));

    /* Initialize video latents with noise */
    srand(42);
    for (int i = seq; i < total_tokens; i++)
        for (int h = 0; h < H3_HIDDEN; h++)
            packed[i * H3_HIDDEN + h] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    /* Token tags: 0=text, 1=video */
    int *token_tags = malloc((size_t)total_tokens * sizeof(int));
    for (int i = 0; i < seq; i++) token_tags[i] = 0;
    for (int i = seq; i < total_tokens; i++) token_tags[i] = 1;

    /* Position IDs: [total_tokens, 3] */
    int *pos_ids = malloc((size_t)total_tokens * 3 * sizeof(int));
    for (int i = 0; i < total_tokens; i++) { pos_ids[i*3] = i; pos_ids[i*3+1] = 0; pos_ids[i*3+2] = 0; }

    /* RoPE tables — from the packed layout when the take provides one (see wubumm_h3_rope.h).
     *
     * The loop below is the LEGACY basis: token index on a single axis, integer positions. It is
     * not the model's rotary embedding (three axes, text-length offset, 5/3 pixel-frame clock), so
     * a take that ships <weights_dir>/positions.txt + rope_inv_freq.f32 replaces it entirely, and
     * H3_ROPE_PACKED=1 refuses to run without it. */
    float *rot_cos = malloc((size_t)total_tokens * H3_ROPE_DIM * sizeof(float));
    float *rot_sin = malloc((size_t)total_tokens * H3_ROPE_DIM * sizeof(float));
    const char *rope_env = getenv("H3_ROPE_PACKED");
    const int rope_required = rope_env && rope_env[0] && rope_env[0] != '0';
    int rope_packed = wubumm_h3_rope_tables_from_dir(weights_dir, total_tokens, rot_cos, rot_sin,
                                                    rope_required);
    if (rope_packed < 0) {
        fprintf(stderr, "[H3] refusing to run on the legacy token-index rotary basis\n");
        return 1;
    }
    if (!rope_packed) {
        fprintf(stderr, "[H3] no packed positions in %s — using the legacy token-index RoPE\n",
                weights_dir);
        for (int p = 0; p < total_tokens; p++)
            for (int d = 0; d < H3_ROPE_DIM/2; d++) {
                float freq = 1.0f / powf(10000.0f, (float)(2*d) / (float)H3_ROPE_DIM);
                float angle = p * freq;
                rot_cos[p*H3_ROPE_DIM+d] = cosf(angle);
                rot_cos[p*H3_ROPE_DIM+d+H3_ROPE_DIM/2] = cosf(angle);
                rot_sin[p*H3_ROPE_DIM+d] = sinf(angle);
                rot_sin[p*H3_ROPE_DIM+d+H3_ROPE_DIM/2] = sinf(angle);
            }
    } else {
        printf("[H3] RoPE from the packed layout: %d rows, 3 axes x 16 freqs\n", total_tokens);
    }

    /* AdaLN indices */
    int *adaln_idx = malloc((size_t)total_tokens * sizeof(int));
    for (int i = 0; i < total_tokens; i++) adaln_idx[i] = token_tags[i];

    /* Denoising loop (flow matching) */
    float temb[H3_TE_DIM] = {0};
    float sigma_max = 14.6f, sigma_min = 0.01f;

    printf("[H3] Denoising: %d steps\n", num_steps);
    clock_t t0 = clock();

    for (int step = 0; step < num_steps; step++) {
        float t = (float)step / (num_steps - 1);
        float sigma = sigma_max * (1.0f - t) + sigma_min * t;
        float dt = (step < num_steps - 1) ?
            (sigma_max * (1.0f - (float)(step+1)/(num_steps-1)) + sigma_min * (float)(step+1)/(num_steps-1) - sigma) : 0;

        /* Time embedding */
        temb[0] = sigma;
        for (int i = 1; i < H3_TE_DIM; i++) temb[i] = 0;

        /* Save x_before */
        float *x_before = malloc((size_t)total_tokens * H3_HIDDEN * sizeof(float));
        memcpy(x_before, packed, (size_t)total_tokens * H3_HIDDEN * sizeof(float));

        /* Forward 50 blocks */
        printf("  Step %d/%d (sigma=%.3f): ", step+1, num_steps, sigma);
        fflush(stdout);
        for (int bl = 0; bl < H3_LAYERS; bl++) {
            forward_block(&blocks[bl], packed, total_tokens, temb, adaln_idx, rot_cos, rot_sin);
            if (bl % 10 == 0) { printf("%d ", bl); fflush(stdout); }
        }
        printf("done\n"); fflush(stdout);

        /* Euler step: v = x - x_before, x = x_before + dt * v */
        for (int i = 0; i < (size_t)total_tokens * H3_HIDDEN; i++)
            packed[i] = x_before[i] + dt * (packed[i] - x_before[i]);

        /* Restore the conditioning rows before the next step's forward pass. This must happen AFTER
         * the Euler update: that update runs over the whole buffer, so leaving it here would move the
         * text rows too. Re-injecting at the end of each step means every forward pass sees the same
         * frozen text, which is what the reference guarantees structurally. */
        memcpy(packed, text_backup, (size_t)seq * H3_HIDDEN * sizeof(float));

        free(x_before);
    }

    float elapsed = (float)(clock() - t0) / CLOCKS_PER_SEC;
    printf("[H3] Denoising done in %.1f seconds\n", elapsed);

    /* Final layer: RMSNorm + video projection */
    float *video_latents = malloc((size_t)num_video * H3_VIDEO_PATCH * sizeof(float));
    for (int i = seq; i < total_tokens; i++) {
        float *row = packed + (size_t)i * H3_HIDDEN;
        /* RMSNorm */
        double ss = 0;
        for (int h = 0; h < H3_HIDDEN; h++) ss += (double)row[h] * row[h];
        float inv = (float)(1.0 / sqrt(ss / H3_HIDDEN + 1e-5));
        for (int h = 0; h < H3_HIDDEN; h++) row[h] = row[h] * inv * final_norm_w[h];
        /* Video projection */
        int vidx = i - seq;
        for (int o = 0; o < H3_VIDEO_PATCH; o++) {
            float sum = final_video_b[o];
            for (int h = 0; h < H3_HIDDEN; h++)
                sum += row[h] * final_video_w[o * H3_HIDDEN + h];
            video_latents[vidx * H3_VIDEO_PATCH + o] = sum;
        }
    }

    /* Save output */
    f = fopen(output_path, "wb");
    int out_hdr[5] = {num_video, H3_VIDEO_PATCH, latent_t, latent_h, latent_w};
    fwrite(out_hdr, sizeof(int), 5, f);
    fwrite(video_latents, sizeof(float), (size_t)num_video * H3_VIDEO_PATCH, f);
    fclose(f);
    printf("[H3] Saved %s (%d x %d)\n", output_path, num_video, H3_VIDEO_PATCH);

    free(packed); free(token_tags); free(pos_ids); free(text_backup);
    free(rot_cos); free(rot_sin); free(adaln_idx);
    free(video_latents);
    return 0;
}
