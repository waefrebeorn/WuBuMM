/*
 * wubumm_h3_vae.c — C11 H3 Video VAE Decoder (v2)
 * 36-block transformer decoder with RoPE, register_tokens, QK norm
 * Matching Wan2GP's MiniMaxH3VideoViTDecoder3d architecture
 *
 * Architecture (Wan2GP reference):
 *   1. x_embedder: Linear(24, 2048)
 *   2. Append register_tokens [4, 2048] + cls_token [1, 2048] (zeros)
 *   3. Compute 3D position IDs -> RoPE cos/sin
 *   4. 36x TransformerBlock (RMSNorm -> Attn(RoPE, QK norm) -> scale1 -> RMSNorm -> FFN(SwiGLU) -> scale2)
 *   5. LayerNorm -> Linear(2048, 3072) -> strip register+cls tokens
 *
 * Build: cl /O2 /std:c11 /Fe:build\h3_vae.exe src\wubumm_h3_vae.c
 * Usage: build\h3_vae.exe <weights_dir> <latents_file> <output_raw>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#define VAE_HIDDEN   2048
#define VAE_HEADS    32
#define VAE_HEAD_DIM 64
#define VAE_FF_HID   8192
#define VAE_FF_OUT   16384
#define VAE_LATENT   24
#define VAE_OUT      3072
#define VAE_BLOCKS   36
#define VAE_REG_TOK  4
#define VAE_CLS_TOK  1
#define VAE_SUFFIX   (VAE_REG_TOK + VAE_CLS_TOK)
#define VAE_ROPE_DIM 48  /* VAE_HEAD_DIM * 0.75 */

/* ---- FP16 ---- */
static float fp16_to_f32(uint16_t h) {
    uint32_t sign = (h >> 15) & 1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f32;
    if (exp == 0) {
        if (mant == 0) f32 = sign << 31;
        else { exp = 1; while (!(mant & 0x400)) { mant <<= 1; exp--; } mant &= 0x3FF;
            f32 = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13); }
    } else if (exp == 31) {
        f32 = (sign << 31) | (0xFF << 23) | (mant << 13);
    } else {
        f32 = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &f32, 4); return f;
}

static float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * x * (1.0f + 0.044715f * x * x)));
}

static float silu(float x) {
    return x / (1.0f + expf(-x));
}

/* ---- Safetensors loader ---- */
typedef struct {
    char *raw;
    size_t json_offset;
    size_t data_offset;
    size_t file_size;
} SafeFile;

static SafeFile *safe_open(const char *path) {
    fprintf(stderr, "  opening %s...\n", path); fflush(stderr);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "  FAILED to open\n"); return NULL; }
    _fseeki64(f, 0, SEEK_END);
    __int64 sz = _ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
    fprintf(stderr, "  file size: %lld MB\n", sz / 1024 / 1024); fflush(stderr);
    SafeFile *sf = calloc(1, sizeof(SafeFile));
    sf->raw = malloc((size_t)sz);
    if (!sf->raw) { fclose(f); free(sf); return NULL; }
    fprintf(stderr, "  reading file...\n"); fflush(stderr);
    size_t nread = fread(sf->raw, 1, (size_t)sz, f);
    fprintf(stderr, "  read %zu MB\n", nread / 1024 / 1024); fflush(stderr);
    fclose(f);
    sf->file_size = (size_t)sz;
    sf->json_offset = 8;
    uint64_t json_sz;
    memcpy(&json_sz, sf->raw, 8);
    sf->data_offset = 8 + json_sz;
    return sf;
}

static char *safe_find(SafeFile *sf, const char *name, int *nelems, int *is_fp16) {
    char key[256];
    snprintf(key, 256, "\"%s\":", name);
    char *p = strstr(sf->raw + sf->json_offset, key);
    if (!p) { fprintf(stderr, "  tensor '%s' not found\n", name); return NULL; }
    char *dt = strstr(p, "\"dtype\":"); dt += 8;
    while (*dt == ' ' || *dt == '\t') dt++;
    *is_fp16 = (dt && strncmp(dt, "\"F16\"", 5) == 0);
    char *sh = strstr(p, "\"shape\":"); sh += 8;
    while (*sh == ' ' || *sh == '[') sh++;
    *nelems = 1;
    while (*sh != ']') {
        while (*sh == ' ' || *sh == ',') sh++;
        int dim = (int)strtol(sh, &sh, 10);
        *nelems *= dim;
    }
    char *off = strstr(p, "\"data_offsets\":"); off += 15;
    while (*off == ' ' || *off == '[') off++;
    uint64_t start = strtoull(off, NULL, 10);
    return sf->raw + sf->data_offset + start;
}

static int load_f32(SafeFile *sf, const char *name, float *dst, int expected_nelems) {
    int nelems, is_fp16;
    char *data = safe_find(sf, name, &nelems, &is_fp16);
    if (!data) return -1;
    if (nelems != expected_nelems) {
        fprintf(stderr, "  tensor '%s': expected %d elems, got %d\n", name, expected_nelems, nelems);
        return -1;
    }
    if (is_fp16) {
        uint16_t *raw = (uint16_t*)data;
        for (int i = 0; i < nelems; i++) dst[i] = fp16_to_f32(raw[i]);
    } else {
        memcpy(dst, data, nelems * sizeof(float));
    }
    return 0;
}

/* ---- Math ---- */
static void rmsnorm(float *out, const float *x, const float *w, int n) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float scale = 1.0f / sqrtf(ss / n + 1e-6f);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
}

/* RMSNorm without weight (for QK norm with elementwise_affine=False) */
static void rmsnorm_noscale(float *out, const float *x, int n) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float scale = 1.0f / sqrtf(ss / n + 1e-6f);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale;
}

static void linear_layer(float *out, const float *x, const float *w, const float *b, int M, int N, int K) {
    /* Tiled GEMM with OpenMP: out[M][N] = x[M][K] * w^T[N][K] + b[N] */
    int m0;
    #pragma omp parallel for schedule(dynamic, 1)
    for (m0 = 0; m0 < M; m0 += 64) {
        int m_end = m0 + 64; if (m_end > M) m_end = M;
        for (int n0 = 0; n0 < N; n0 += 64) {
            int n_end = n0 + 64; if (n_end > N) n_end = N;
            for (int k0 = 0; k0 < K; k0 += 64) {
                int k_end = k0 + 64; if (k_end > K) k_end = K;
                for (int m = m0; m < m_end; m++) {
                    const float *xm = x + (size_t)m * K;
                    for (int n = n0; n < n_end; n++) {
                        const float *wn = w + (size_t)n * K;
                        float sum = (k0 == 0) ? 0 : out[(size_t)m * N + n];
                        int k;
                        for (k = k0; k < k_end - 3; k += 4) {
                            sum += xm[k] * wn[k] + xm[k+1] * wn[k+1]
                                 + xm[k+2] * wn[k+2] + xm[k+3] * wn[k+3];
                        }
                        for (; k < k_end; k++) sum += xm[k] * wn[k];
                        out[(size_t)m * N + n] = sum;
                    }
                }
            }
        }
    }
    /* Add bias */
    if (b) {
        for (int m = 0; m < M; m++) {
            float *om = out + (size_t)m * N;
            for (int n = 0; n < N; n++) om[n] += b[n];
        }
    }
}

/* Tiled matrix multiply: out[M][N] = x[M][K] * w^T[N][K] (i.e., w is [N][K]) */
/* Cache-friendly with 64x64 tiles */
#define TILE_M 64
#define TILE_N 64
#define TILE_K 64
static void matmul_tiled(float *out, const float *x, const float *w, int M, int N, int K) {
    int m0;
    #pragma omp parallel for schedule(dynamic, 1)
    for (m0 = 0; m0 < M; m0 += TILE_M) {
        int m_end = m0 + TILE_M; if (m_end > M) m_end = M;
        for (int n0 = 0; n0 < N; n0 += TILE_N) {
            int n_end = n0 + TILE_N; if (n_end > N) n_end = N;
            for (int k0 = 0; k0 < K; k0 += TILE_K) {
                int k_end = k0 + TILE_K; if (k_end > K) k_end = K;
                for (int m = m0; m < m_end; m++) {
                    const float *xm = x + (size_t)m * K;
                    for (int n = n0; n < n_end; n++) {
                        const float *wn = w + (size_t)n * K;
                        float sum = (k0 == 0) ? 0 : out[(size_t)m * N + n];
                        int k;
                        for (k = k0; k < k_end - 3; k += 4) {
                            sum += xm[k] * wn[k] + xm[k+1] * wn[k+1]
                                 + xm[k+2] * wn[k+2] + xm[k+3] * wn[k+3];
                        }
                        for (; k < k_end; k++) sum += xm[k] * wn[k];
                        out[(size_t)m * N + n] = sum;
                    }
                }
            }
        }
    }
}

/* ---- VAE Decoder ---- */
typedef struct {
    float *x_embed_w, *x_embed_b;
    float *norm_out_w, *norm_out_b;
    float *proj_out_w, *proj_out_b;

    float *bn1[VAE_BLOCKS], *bn2[VAE_BLOCKS];
    float *bqkv_w[VAE_BLOCKS], *bqkv_b[VAE_BLOCKS];
    float *bout_w[VAE_BLOCKS], *bout_b[VAE_BLOCKS];
    float *bw1_w[VAE_BLOCKS], *bw1_b[VAE_BLOCKS];
    float *bw2_w[VAE_BLOCKS], *bw2_b[VAE_BLOCKS];
    float *scale1[VAE_BLOCKS], *scale2[VAE_BLOCKS];

    /* Normalization params */
    float latents_mean[VAE_LATENT], latents_std[VAE_LATENT];
    float post_quant_w[VAE_LATENT * VAE_LATENT], post_quant_b[VAE_LATENT];

    /* Register tokens (shared, appended to sequence) */
    float *reg_tokens;  /* [VAE_REG_TOK, VAE_HIDDEN] */

    /* Buffers */
    float *x, *norm1, *norm2, *qkv, *attn_out, *ff1, *ff2, *tmp;
    float *q_buf, *k_buf;  /* per-head Q, K for RoPE + QK norm */
    int seq;
} VAE;

static int vae_load(VAE *v, const char *weights_dir) {
    char path[1024];
    snprintf(path, 1024, "%s/MiniMax-H3-video_vae_fp16.safetensors", weights_dir);
    SafeFile *sf = safe_open(path);
    if (!sf) return -1;

    fprintf(stderr, "VAE: loading weights...\n");
    fflush(stderr);

    v->x_embed_w = malloc(VAE_HIDDEN * VAE_LATENT * 4);
    fprintf(stderr, "  x_embed_w allocated\n"); fflush(stderr);
    v->x_embed_b = malloc(VAE_HIDDEN * 4);
    v->norm_out_w = malloc(VAE_HIDDEN * 4);
    v->norm_out_b = malloc(VAE_HIDDEN * 4);
    v->proj_out_w = malloc(VAE_OUT * VAE_HIDDEN * 4);
    fprintf(stderr, "  proj_out_w allocated (%d MB)\n", (VAE_OUT * VAE_HIDDEN * 4) / 1024 / 1024); fflush(stderr);
    v->proj_out_b = malloc(VAE_OUT * 4);

    load_f32(sf, "decoder.x_embedder.weight", v->x_embed_w, VAE_HIDDEN * VAE_LATENT);
    load_f32(sf, "decoder.x_embedder.bias", v->x_embed_b, VAE_HIDDEN);
    load_f32(sf, "decoder.norm_out.weight", v->norm_out_w, VAE_HIDDEN);
    load_f32(sf, "decoder.norm_out.bias", v->norm_out_b, VAE_HIDDEN);
    load_f32(sf, "decoder.proj_out.weight", v->proj_out_w, VAE_OUT * VAE_HIDDEN);
    load_f32(sf, "decoder.proj_out.bias", v->proj_out_b, VAE_OUT);

    /* Load normalization params */
    load_f32(sf, "latents_mean", v->latents_mean, VAE_LATENT);
    load_f32(sf, "latents_std", v->latents_std, VAE_LATENT);
    load_f32(sf, "post_quant_conv.weight", v->post_quant_w, VAE_LATENT * VAE_LATENT);
    load_f32(sf, "post_quant_conv.bias", v->post_quant_b, VAE_LATENT);

    /* Shared register tokens */
    v->reg_tokens = malloc(VAE_REG_TOK * VAE_HIDDEN * 4);
    if (load_f32(sf, "decoder.register_tokens", v->reg_tokens, VAE_REG_TOK * VAE_HIDDEN) != 0) {
        /* Fallback: zeros (Wan2GP uses zeros for register_tokens) */
        fprintf(stderr, "  WARNING: decoder.register_tokens not found, using zeros\n");
        memset(v->reg_tokens, 0, VAE_REG_TOK * VAE_HIDDEN * 4);
    }

    for (int i = 0; i < VAE_BLOCKS; i++) {
        char name[256];
        v->bn1[i] = malloc(VAE_HIDDEN * 4);
        v->bn2[i] = malloc(VAE_HIDDEN * 4);
        v->bqkv_w[i] = malloc(3 * VAE_HIDDEN * VAE_HIDDEN * 4);
        v->bqkv_b[i] = malloc(3 * VAE_HIDDEN * 4);
        v->bout_w[i] = malloc(VAE_HIDDEN * VAE_HIDDEN * 4);
        v->bout_b[i] = malloc(VAE_HIDDEN * 4);
        v->bw1_w[i] = malloc(VAE_FF_OUT * VAE_HIDDEN * 4);
        v->bw1_b[i] = malloc(VAE_FF_OUT * 4);
        v->bw2_w[i] = malloc(VAE_HIDDEN * VAE_FF_HID * 4);
        v->bw2_b[i] = malloc(VAE_HIDDEN * 4);
        v->scale1[i] = malloc(VAE_HIDDEN * 4);
        v->scale2[i] = malloc(VAE_HIDDEN * 4);

        snprintf(name, 256, "decoder.transformer_blocks.%d.norm1.weight", i);
        load_f32(sf, name, v->bn1[i], VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.norm2.weight", i);
        load_f32(sf, name, v->bn2[i], VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.attn.to_qkv.weight", i);
        load_f32(sf, name, v->bqkv_w[i], 3 * VAE_HIDDEN * VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.attn.to_qkv.bias", i);
        load_f32(sf, name, v->bqkv_b[i], 3 * VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.attn.to_out.weight", i);
        load_f32(sf, name, v->bout_w[i], VAE_HIDDEN * VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.attn.to_out.bias", i);
        load_f32(sf, name, v->bout_b[i], VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.ff.w1.weight", i);
        load_f32(sf, name, v->bw1_w[i], VAE_FF_OUT * VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.ff.w1.bias", i);
        load_f32(sf, name, v->bw1_b[i], VAE_FF_OUT);
        snprintf(name, 256, "decoder.transformer_blocks.%d.ff.w2.weight", i);
        load_f32(sf, name, v->bw2_w[i], VAE_HIDDEN * VAE_FF_HID);
        snprintf(name, 256, "decoder.transformer_blocks.%d.ff.w2.bias", i);
        load_f32(sf, name, v->bw2_b[i], VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.scale1", i);
        load_f32(sf, name, v->scale1[i], VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.scale2", i);
        load_f32(sf, name, v->scale2[i], VAE_HIDDEN);
    }

    free(sf->raw); free(sf);
    fprintf(stderr, "VAE: weights loaded OK\n");
    return 0;
}

/* Apply RoPE to Q or K: rotate first rope_dim channels using cos/sin */
static void apply_rope(float *q, int seq, int heads, int head_dim,
                       const float *cos, const float *sin, int rope_dim) {
    /* cos/sin shape: [seq, 1, rope_dim] (broadcast over heads) */
    for (int s = 0; s < seq; s++) {
        const float *c = cos + s * rope_dim;
        const float *sn = sin + s * rope_dim;
        for (int h = 0; h < heads; h++) {
            float *qh = q + (size_t)s * heads * head_dim + h * head_dim;
            int half = rope_dim / 2;
            for (int d = 0; d < half; d++) {
                float q0 = qh[d];
                float q1 = qh[d + half];
                qh[d]        = q0 * c[d] - q1 * sn[d];
                qh[d + half] = q1 * c[d + half] + q0 * sn[d + half];
            }
        }
    }
}

/* QK norm: RMSNorm per head without weight (elementwise_affine=False) */
static void qk_norm(float *q, int seq, int heads, int head_dim) {
    for (int s = 0; s < seq; s++) {
        for (int h = 0; h < heads; h++) {
            float *qh = q + (size_t)s * heads * head_dim + h * head_dim;
            rmsnorm_noscale(qh, qh, head_dim);
        }
    }
}

static void vae_decode_block(VAE *v, int blk, float *x, int seq,
                             const float *rope_cos, const float *rope_sin) {
    float *n1 = v->norm1, *n2 = v->norm2, *qkv_buf = v->qkv, *ao = v->attn_out;
    float *f1 = v->ff1, *f2 = v->ff2, *tmp = v->tmp;
    float *q_buf = v->q_buf, *k_buf = v->k_buf;

    int H = VAE_HEADS, D = VAE_HEAD_DIM;

    /* RMSNorm 1 */
    for (int s = 0; s < seq; s++)
        rmsnorm(n1 + s * VAE_HIDDEN, x + s * VAE_HIDDEN, v->bn1[blk], VAE_HIDDEN);

    /* QKV projection */
    linear_layer(qkv_buf, n1, v->bqkv_w[blk], v->bqkv_b[blk], seq, 3 * VAE_HIDDEN, VAE_HIDDEN);

    /* Deinterleave Q, K, V and apply RoPE + QK norm */
    /* qkv layout: [seq, 3*H*D] with interleaved heads (head0_q, head0_k, head0_v, head1_q, ...) */
    /* Actually: Wan2GP uses interleaved: for each head, q,k,v are contiguous */
    /* The weight is [3*H*D, H*D] and produces [seq, 3*H*D] */
    /* Layout: [seq, head0_q(D), head0_k(D), head0_v(D), head1_q(D), ...] */
    for (int s = 0; s < seq; s++) {
        const float *src = qkv_buf + s * 3 * VAE_HIDDEN;
        for (int h = 0; h < H; h++) {
            /* Q: src[h*3*D ... h*3*D+D) */
            for (int d = 0; d < D; d++)
                q_buf[(size_t)s * H * D + h * D + d] = src[h * 3 * D + d];
            /* K: src[h*3*D+D ... h*3*D+2D) */
            for (int d = 0; d < D; d++)
                k_buf[(size_t)s * H * D + h * D + d] = src[h * 3 * D + D + d];
        }
    }

    /* Apply RoPE to Q and K */
    apply_rope(q_buf, seq, H, D, rope_cos, rope_sin, VAE_ROPE_DIM);
    apply_rope(k_buf, seq, H, D, rope_cos, rope_sin, VAE_ROPE_DIM);

    /* QK norm (per-head, no weight) */
    qk_norm(q_buf, seq, H, D);
    qk_norm(k_buf, seq, H, D);

    /* Transpose Q, K from [seq, H, D] to [seq, H*D] for matmul */
    /* q_buf is already [seq, H*D], k_buf is [seq, H*D] */
    /* V: extract from qkv_buf [seq, 3*H*D] -> v_layout [seq, H*D] */
    size_t HD = (size_t)H * D;
    float *v_layout = (float*)malloc(seq * HD * sizeof(float));
    for (int s = 0; s < seq; s++) {
        const float *src = qkv_buf + s * 3 * VAE_HIDDEN;
        float *dst = v_layout + s * HD;
        for (int h = 0; h < H; h++) {
            for (int d = 0; d < D; d++) {
                dst[h * D + d] = src[h * 3 * D + 2 * D + d];
            }
        }
    }

    /* Compute Q*K^T -> scores [seq, seq] using tiled matmul */
    float *scores = (float*)calloc((size_t)seq * seq, sizeof(float));
    matmul_tiled(scores, q_buf, k_buf, seq, seq, HD);

    /* Scale by 1/sqrt(D) */
    float scale = 1.0f / sqrtf((float)D);
    for (size_t i = 0; i < (size_t)seq * seq; i++) scores[i] *= scale;

    /* Softmax per row (online) */
    int s;
    #pragma omp parallel for schedule(dynamic, 64)
    for (s = 0; s < seq; s++) {
        float *row = scores + (size_t)s * seq;
        float max_val = row[0];
        for (int t = 1; t < seq; t++) if (row[t] > max_val) max_val = row[t];
        float sum = 0;
        for (int t = 0; t < seq; t++) { row[t] = expf(row[t] - max_val); sum += row[t]; }
        float inv_sum = 1.0f / sum;
        for (int t = 0; t < seq; t++) row[t] *= inv_sum;
    }

    /* Compute scores * V -> attn_out [seq, H*D] using tiled matmul */
    /* scores[seq, seq] * v_layout[seq, HD] -> ao_flat[seq, HD] */
    float *ao_flat = (float*)calloc(seq * HD, sizeof(float));
    matmul_tiled(ao_flat, scores, v_layout, seq, HD, seq);

    /* Transpose attn_out from [seq, H*D] to interleaved [seq, H*D] -> ao [seq, 3*H*D] format */
    /* Actually ao is [seq, H*D] which is what we need for output proj */
    /* Copy to ao with interleaved head layout for output proj */
    memset(ao, 0, seq * VAE_HIDDEN * sizeof(float));
    for (int s = 0; s < seq; s++) {
        const float *src = ao_flat + s * HD;
        float *dst = ao + s * VAE_HIDDEN;
        for (int h = 0; h < H; h++) {
            for (int d = 0; d < D; d++) {
                dst[h * D + d] = src[h * D + d];
            }
        }
    }

    free(scores);
    free(v_layout);
    free(ao_flat);

    /* Output proj + residual (with scale1) */
    linear_layer(tmp, ao, v->bout_w[blk], v->bout_b[blk], seq, VAE_HIDDEN, VAE_HIDDEN);
    for (int i = 0; i < seq * VAE_HIDDEN; i++) x[i] += tmp[i] * v->scale1[blk][i % VAE_HIDDEN];

    /* RMSNorm 2 */
    for (int s = 0; s < seq; s++)
        rmsnorm(n2 + s * VAE_HIDDEN, x + s * VAE_HIDDEN, v->bn2[blk], VAE_HIDDEN);

    /* FFN: SwiGLU with SiLU */
    linear_layer(f1, n2, v->bw1_w[blk], v->bw1_b[blk], seq, VAE_FF_OUT, VAE_HIDDEN);
    for (int i = 0; i < seq * VAE_FF_HID; i++)
        f2[i] = silu(f1[i]) * f1[i + seq * VAE_FF_HID];

    /* Down proj + residual (with scale2) */
    linear_layer(tmp, f2, v->bw2_w[blk], v->bw2_b[blk], seq, VAE_HIDDEN, VAE_FF_HID);
    for (int i = 0; i < seq * VAE_HIDDEN; i++) x[i] += tmp[i] * v->scale2[blk][i % VAE_HIDDEN];
}

/* Compute 3D position IDs and RoPE cos/sin */
static void compute_rope(float *cos_out, float *sin_out,
                         int latent_t, int latent_h, int latent_w) {
    /* Position IDs: length-normalized to [-1, 1) per axis */
    float t_coords[64], h_coords[64], w_coords[64];
    for (int i = 0; i < latent_t; i++) t_coords[i] = 2.0f * (i + 0.5f) / latent_t - 1.0f;
    for (int i = 0; i < latent_h; i++) h_coords[i] = 2.0f * (i + 0.5f) / latent_h - 1.0f;
    for (int i = 0; i < latent_w; i++) w_coords[i] = 2.0f * (i + 0.5f) / latent_w - 1.0f;

    int num_patches = latent_t * latent_h * latent_w;

    /* inv_freq: size rope_dim/2 = 24 */
    /* For 3D: dim must be divisible by 2*3=6, 48/6=8 */
    /* inv_freq has 48/2 = 24 entries */
    float inv_freq[48];
    int freq_per_axis = VAE_ROPE_DIM / (2 * 3);  /* 8 */
    for (int i = 0; i < freq_per_axis; i++) {
        /* 2*n_dim/dim = 6/48 = 0.125 per step: the reference is
           inv_freq = 1/rotary_base ** arange(0, 1, 2*n_dim/dim), i.e. 100^-(i/8).
           Using (2*i)/48 here gave i/24 -- three times too slow, so positions barely moved. */
        float f = 1.0f / powf(100.0f, (2.0f * i * 3.0f) / VAE_ROPE_DIM);
        /* Repeat for each of the 3 axes, interleaved */
        for (int ax = 0; ax < 3; ax++) {
            inv_freq[i * 3 + ax] = f;
        }
    }
    /* Actually: Wan2GP computes angles = 2*pi * pos_ids * inv_freq
       where inv_freq has rope_dim entries (48), computed as:
       inv_freq[i] = 1 / theta^(2*i/dim) for i in 0..dim/2-1, then tiled for 3 axes
       The angles shape is [N, 3] * [dim] -> [N, 3, dim], then flattened to [N, 3*dim/3] = [N, dim]
       Wait, let me re-read the Wan2GP code...
    */

    /* From Wan2GP:
       inv_freq = 1/theta^arange(0, 1, 2*num_axes/dim)  -> size = dim/(2*num_axes) = 48/6 = 8
       angles = 2*pi * pos_ids[N,3,1] * inv_freq[1,1,1,8] -> [N, 3, 8]
       angles.flatten(2,3) -> [N, 3*8] = [N, 24]
       .tile(2) -> [N, 48]
       .unsqueeze(2) -> [N, 1, 48]
    */

    /* Recompute properly */
    float inv_freq2[8];
    /* 100^-(i/8), matching arange(0, 1, 2*n_dim/dim) with n_dim=3, dim=48. */
    for (int i = 0; i < 8; i++)
        inv_freq2[i] = 1.0f / powf(100.0f, (2.0f * i * 3.0f) / VAE_ROPE_DIM);

    /* Compute cos/sin for each token */
    int idx = 0;
    for (int ti = 0; ti < latent_t; ti++) {
        for (int hi = 0; hi < latent_h; hi++) {
            for (int wi = 0; wi < latent_w; wi++) {
                float pos[3] = {t_coords[ti], h_coords[hi], w_coords[wi]};
                /* angles: [3, 8] flattened to [24], then tiled to [48] */
                float angles[48];
                for (int ax = 0; ax < 3; ax++) {
                    for (int f = 0; f < 8; f++) {
                        angles[ax * 8 + f] = 2.0f * 3.14159265f * pos[ax] * inv_freq2[f];
                    }
                }
                /* Tile: repeat each angle twice */
                for (int f = 0; f < 24; f++) {
                    angles[24 + f] = angles[f];
                }
                /* cos/sin */
                for (int d = 0; d < 48; d++) {
                    cos_out[idx * 48 + d] = cosf(angles[d]);
                    sin_out[idx * 48 + d] = sinf(angles[d]);
                }
                idx++;
            }
        }
    }

    /* For register_tokens + cls_token: position IDs are zeros -> cos=1, sin=0 */
    for (int s = num_patches; s < num_patches + VAE_SUFFIX; s++) {
        for (int d = 0; d < 48; d++) {
            cos_out[s * 48 + d] = 1.0f;
            sin_out[s * 48 + d] = 0.0f;
        }
    }
}

int main(int argc, char **argv) {
    fprintf(stderr, "VAE: starting, argc=%d\n", argc);
    fflush(stderr);
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <weights_dir> <latents_file> <output_raw> [num_blocks] [seq_div]\n", argv[0]);
        fprintf(stderr, "  seq_div: divide sequence length by this (for fast testing)\n");
        return 1;
    }

    const char *weights_dir = argv[1];
    const char *latents_file = argv[2];
    const char *output_file = argv[3];

    /* Load VAE */
    VAE *v = calloc(1, sizeof(VAE));
    if (vae_load(v, weights_dir) != 0) return 1;

    /* Load latents [seq, 24] */
    FILE *f = fopen(latents_file, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", latents_file); return 1; }
    int dims[2];
    fread(dims, sizeof(int), 2, f);
    int seq = dims[0];
    int latent_ch = dims[1];
    if (latent_ch != VAE_LATENT && latent_ch != 96) {
        fprintf(stderr, "Expected %d or 96 latent channels, got %d\n", VAE_LATENT, latent_ch);
        return 1;
    }
    float *latents = malloc(seq * latent_ch * sizeof(float));
    fread(latents, sizeof(float), seq * latent_ch, f);
    fclose(f);

    fprintf(stderr, "VAE: decoding [%d, %d] latents...\n", seq, latent_ch);

    /* Copy latents directly (NO normalization — reference VAE decode does NOT apply z*std+mean) */
    float *latents_norm = malloc(seq * VAE_LATENT * sizeof(float));
    if (latent_ch == 96) {
        for (int s = 0; s < seq; s++)
            for (int c = 0; c < VAE_LATENT; c++)
                latents_norm[s * VAE_LATENT + c] = latents[s * 96 + c];
    } else {
        memcpy(latents_norm, latents, seq * VAE_LATENT * sizeof(float));
    }

    /* Apply post_quant_conv (1x1x1 conv) */
    float *latents_pq = malloc(seq * VAE_LATENT * sizeof(float));
    for (int s = 0; s < seq; s++) {
        for (int c = 0; c < VAE_LATENT; c++) {
            float sum = v->post_quant_b[c];
            for (int k = 0; k < VAE_LATENT; k++)
                sum += latents_norm[s * VAE_LATENT + k] * v->post_quant_w[c * VAE_LATENT + k];
            latents_pq[s * VAE_LATENT + c] = sum;
        }
    }

    fprintf(stderr, "  After norm+pq: [%.4f, %.4f]\n",
            latents_pq[0], latents_pq[seq * VAE_LATENT - 1]);
    fflush(stderr);

    /* Compute 3D position IDs and RoPE */
    /* Latent shape: [1, 24, 7, 16, 28] -> T=7, H=16, W=28 */
    int latent_t = 7, latent_h = 16, latent_w = 28;
    int num_patches = latent_t * latent_h * latent_w;  /* 3136 */
    int seq_full = num_patches + VAE_SUFFIX;  /* 3141 */

    float *rope_cos = malloc(seq_full * VAE_ROPE_DIM * sizeof(float));
    float *rope_sin = malloc(seq_full * VAE_ROPE_DIM * sizeof(float));
    compute_rope(rope_cos, rope_sin, latent_t, latent_h, latent_w);

    /* Allocate buffers for full sequence (latents + register + cls) */
    v->seq = seq_full;
    v->x = malloc(seq_full * VAE_HIDDEN * sizeof(float));
    v->norm1 = malloc(seq_full * VAE_HIDDEN * sizeof(float));
    v->norm2 = malloc(seq_full * VAE_HIDDEN * sizeof(float));
    v->qkv = malloc(seq_full * 3 * VAE_HIDDEN * sizeof(float));
    v->attn_out = malloc(seq_full * VAE_HIDDEN * sizeof(float));
    v->ff1 = malloc(seq_full * VAE_FF_OUT * sizeof(float));
    v->ff2 = malloc(seq_full * VAE_FF_HID * sizeof(float));
    v->tmp = malloc(seq_full * VAE_HIDDEN * sizeof(float));
    v->q_buf = malloc(seq_full * VAE_HEADS * VAE_HEAD_DIM * sizeof(float));
    v->k_buf = malloc(seq_full * VAE_HEADS * VAE_HEAD_DIM * sizeof(float));

    /* Project latents to hidden dim -> tokens [0..num_patches-1] */
    linear_layer(v->x, latents_pq, v->x_embed_w, v->x_embed_b, num_patches, VAE_HIDDEN, VAE_LATENT);

    /* Append register tokens -> tokens [num_patches..num_patches+3] */
    memcpy(v->x + num_patches * VAE_HIDDEN, v->reg_tokens, VAE_REG_TOK * VAE_HIDDEN * sizeof(float));

    /* Append cls token (zeros) -> token [num_patches+4] */
    memset(v->x + (num_patches + VAE_REG_TOK) * VAE_HIDDEN, 0, VAE_CLS_TOK * VAE_HIDDEN * sizeof(float));

    free(latents);
    free(latents_norm);
    free(latents_pq);

    /* Debug: check x_embedder output */
    {
        float xmin = 1e30f, xmax = -1e30f;
        for (int i = 0; i < seq_full * VAE_HIDDEN; i++) {
            if (v->x[i] < xmin) xmin = v->x[i];
            if (v->x[i] > xmax) xmax = v->x[i];
        }
        fprintf(stderr, "    x_embed range: [%.6f, %.6f]\n", xmin, xmax);
    }

    /* Run transformer blocks */
    int num_blocks = VAE_BLOCKS;
    if (argc > 4) num_blocks = atoi(argv[4]);
    if (num_blocks > VAE_BLOCKS) num_blocks = VAE_BLOCKS;
    if (num_blocks < 1) num_blocks = 1;
    fprintf(stderr, "  Running %d blocks...\n", num_blocks);
    fflush(stderr);

    for (int bl = 0; bl < num_blocks; bl++) {
        vae_decode_block(v, bl, v->x, seq_full, rope_cos, rope_sin);
        fprintf(stderr, "  VAE block %d/%d done\n", bl+1, VAE_BLOCKS);
        fflush(stderr);
    }

    /* LayerNorm (norm_out) */
    for (int s = 0; s < seq_full; s++)
        rmsnorm(v->norm1 + s * VAE_HIDDEN, v->x + s * VAE_HIDDEN, v->norm_out_w, VAE_HIDDEN);
    /* Add bias */
    for (int s = 0; s < seq_full; s++)
        for (int i = 0; i < VAE_HIDDEN; i++)
            v->norm1[s * VAE_HIDDEN + i] += v->norm_out_b[i];

    /* DEBUG: check hidden state before proj_out */
    {
        float hmin = 1e30f, hmax = -1e30f, hmean = 0;
        for (int i = 0; i < VAE_HIDDEN; i++) {
            float v0 = v->norm1[i];
            if (v0 < hmin) hmin = v0;
            if (v0 > hmax) hmax = v0;
            hmean += v0;
        }
        hmean /= VAE_HIDDEN;
        fprintf(stderr, "    DEBUG hidden[0]: min=%.6f max=%.6f mean=%.6f\n", hmin, hmax, hmean);
        /* Check a few specific dims */
        fprintf(stderr, "    DEBUG hidden[0][0..5]: %.4f %.4f %.4f %.4f %.4f %.4f\n",
            v->norm1[0], v->norm1[1], v->norm1[2], v->norm1[3], v->norm1[4], v->norm1[5]);
        fprintf(stderr, "    DEBUG hidden[0][1020..1024]: %.4f %.4f %.4f %.4f\n",
            v->norm1[1020], v->norm1[1021], v->norm1[1022], v->norm1[1023]);
    }

    /* proj_out: [seq_full, VAE_HIDDEN] -> [seq_full, VAE_OUT] */
    float *output_full = malloc(seq_full * VAE_OUT * sizeof(float));
    linear_layer(output_full, v->norm1, v->proj_out_w, v->proj_out_b, seq_full, VAE_OUT, VAE_HIDDEN);

    /* DEBUG: check output */
    fprintf(stderr, "    DEBUG output[0][0..8]: %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
        output_full[0], output_full[1], output_full[2], output_full[3], output_full[4],
        output_full[5], output_full[6], output_full[7], output_full[8]);

    /* Strip register+cls tokens: take only [0..num_patches-1] */
    /* Write output as [num_patches, VAE_OUT] */
    FILE *out = fopen(output_file, "wb");
    if (!out) { fprintf(stderr, "Cannot open %s\n", output_file); return 1; }
    int out_dims[2] = {num_patches, VAE_OUT};
    fwrite(out_dims, sizeof(int), 2, out);
    fwrite(output_full, sizeof(float), num_patches * VAE_OUT, out);
    fclose(out);

    fprintf(stderr, "VAE: output saved to %s [%d, %d]\n", output_file, num_patches, VAE_OUT);

    /* Cleanup */
    free(output_full);
    free(rope_cos); free(rope_sin);
    free(v->x); free(v->norm1); free(v->norm2); free(v->qkv);
    free(v->attn_out); free(v->ff1); free(v->ff2); free(v->tmp);
    free(v->q_buf); free(v->k_buf);
    free(v);
    return 0;
}
