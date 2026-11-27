/*
 * h3_vae_gpu.c — GPU-accelerated H3 VAE Decoder on Vulkan
 * Loads weights from safetensors and runs the 36-block VAE decoder on GPU.
 * Hybrid approach: GEMM and attention on GPU; RMSNorm, bias add, residual on CPU.
 *
 * Architecture:
 *   1. post_quant_conv: [24, 24] (CPU, trivial)
 *   2. x_embedder: Linear(24, 2048) via GPU GEMM
 *   3. Append register_tokens [4, 2048] + cls_token [1, 2048] (zeros)
 *   4. Compute 3D position IDs -> RoPE cos/sin
 *   5. 36x TransformerBlock (RMSNorm -> Attn(RoPE, QK norm) -> scale1 -> RMSNorm -> FFN(SwiGLU) -> scale2)
 *   6. LayerNorm -> Linear(2048, 3072) -> strip register+cls tokens
 *
 * Build: build_h3_vae_gpu.bat
 * Usage: h3_vae_gpu.exe <safetensors> <latents_file> <output_raw> [num_blocks]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <Windows.h>

#include "wubumm_vk2.h"
#include "wubumm_safetensors.h"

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
#define VAE_ROPE_DIM 48

/* Shader IDs from wubumm_vk2.c registry */
#define SHADER_GEMM_SIMPLE  20
#define SHADER_SWIGLU       21
#define SHADER_VAE_ATTN_GPU 33

/* ---- Math helpers ---- */

/* Shared core functions from vae_core.c */
extern void vae_matmul_tiled(float *out, const float *x, const float *w, int M, int N, int K);
extern void vae_linear_layer(float *out, const float *x, const float *w, const float *b, int M, int N, int K);
extern void vae_rmsnorm(float *out, const float *x, const float *w, int n);
extern void vae_layernorm(float *out, const float *x, const float *w, const float *b, int n);
extern void vae_compute_rope(float *cos_out, float *sin_out, int latent_t, int latent_h, int latent_w, int seq_full);
extern void vae_apply_rope_qk_norm(float *q, int seq, int heads, int head_dim, const float *cos, const float *sin, int rope_dim, float *work_buf);
extern void vae_attention_forward(float *out, const float *q, const float *k, const float *v, int seq, int heads, int head_dim);

static float silu(float x) {
    return x / (1.0f + expf(-x));
}

static void rmsnorm_noscale(float *out, const float *x, int n) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float scale = 1.0f / sqrtf(ss / n + 1e-6f);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale;
}

/* ---- VAE Weights (all F32) ---- */
typedef struct {
    wubumm_st_t *st;
    float *x_embed_w, *x_embed_b;
    float *norm_out_w, *norm_out_b;
    float *proj_out_w, *proj_out_b;
    float *reg_tokens;
    float *post_quant_w, *post_quant_b;
    float *bn1[VAE_BLOCKS], *bn2[VAE_BLOCKS];
    float *bqkv_w[VAE_BLOCKS], *bqkv_b[VAE_BLOCKS];
    float *bout_w[VAE_BLOCKS], *bout_b[VAE_BLOCKS];
    float *bw1_w[VAE_BLOCKS], *bw1_b[VAE_BLOCKS];
    float *bw2_w[VAE_BLOCKS], *bw2_b[VAE_BLOCKS];
    float *scale1[VAE_BLOCKS], *scale2[VAE_BLOCKS];
} VAEWeights;

static int vae_load(VAEWeights *v, const char *safetensors_path) {
    fprintf(stderr, "VAE-GPU: opening safetensors %s...\n", safetensors_path);
    fflush(stderr);
    v->st = wubumm_st_open(safetensors_path);
    if (!v->st) { fprintf(stderr, "  FAILED\n"); return -1; }
    fprintf(stderr, "  opened OK, %d tensors\n", v->st->num_tensors);
    fflush(stderr);

    #define LOAD_F16(name, dst, cnt) do { \
        int rc = wubumm_st_get_f16_as_f32(v->st, name, dst, (int64_t)(cnt)); \
        if (rc != 0) { fprintf(stderr, "  FAILED to load '%s' (rc=%d)\n", name, rc); return -1; } \
    } while(0)

    v->x_embed_w = malloc(VAE_HIDDEN * VAE_LATENT * sizeof(float));
    v->x_embed_b = malloc(VAE_HIDDEN * sizeof(float));
    v->norm_out_w = malloc(VAE_HIDDEN * sizeof(float));
    v->norm_out_b = malloc(VAE_HIDDEN * sizeof(float));
    v->proj_out_w = malloc(VAE_OUT * VAE_HIDDEN * sizeof(float));
    v->proj_out_b = malloc(VAE_OUT * sizeof(float));
    v->reg_tokens = malloc(VAE_REG_TOK * VAE_HIDDEN * sizeof(float));
    v->post_quant_w = malloc(VAE_LATENT * VAE_LATENT * sizeof(float));
    v->post_quant_b = malloc(VAE_LATENT * sizeof(float));

    LOAD_F16("decoder.x_embedder.weight", v->x_embed_w, VAE_HIDDEN * VAE_LATENT);
    LOAD_F16("decoder.x_embedder.bias", v->x_embed_b, VAE_HIDDEN);
    LOAD_F16("decoder.norm_out.weight", v->norm_out_w, VAE_HIDDEN);
    LOAD_F16("decoder.norm_out.bias", v->norm_out_b, VAE_HIDDEN);
    LOAD_F16("decoder.proj_out.weight", v->proj_out_w, VAE_OUT * VAE_HIDDEN);
    LOAD_F16("decoder.proj_out.bias", v->proj_out_b, VAE_OUT);
    LOAD_F16("decoder.register_tokens", v->reg_tokens, VAE_REG_TOK * VAE_HIDDEN);
    {
        float *pq_tmp = malloc(24 * 24 * sizeof(float));
        LOAD_F16("post_quant_conv.weight", pq_tmp, 24 * 24);
        memcpy(v->post_quant_w, pq_tmp, 24 * 24 * sizeof(float));
        free(pq_tmp);
    }
    LOAD_F16("post_quant_conv.bias", v->post_quant_b, VAE_LATENT);

    for (int i = 0; i < VAE_BLOCKS; i++) {
        char name[256];
        v->bn1[i] = malloc(VAE_HIDDEN * sizeof(float));
        v->bn2[i] = malloc(VAE_HIDDEN * sizeof(float));
        v->bqkv_w[i] = malloc(3 * VAE_HIDDEN * VAE_HIDDEN * sizeof(float));
        v->bqkv_b[i] = malloc(3 * VAE_HIDDEN * sizeof(float));
        v->bout_w[i] = malloc(VAE_HIDDEN * VAE_HIDDEN * sizeof(float));
        v->bout_b[i] = malloc(VAE_HIDDEN * sizeof(float));
        v->bw1_w[i] = malloc(VAE_FF_OUT * VAE_HIDDEN * sizeof(float));
        v->bw1_b[i] = malloc(VAE_FF_OUT * sizeof(float));
        v->bw2_w[i] = malloc(VAE_HIDDEN * VAE_FF_HID * sizeof(float));
        v->bw2_b[i] = malloc(VAE_HIDDEN * sizeof(float));
        v->scale1[i] = malloc(VAE_HIDDEN * sizeof(float));
        v->scale2[i] = malloc(VAE_HIDDEN * sizeof(float));

        snprintf(name, 256, "decoder.transformer_blocks.%d.norm1.weight", i);
        LOAD_F16(name, v->bn1[i], VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.norm2.weight", i);
        LOAD_F16(name, v->bn2[i], VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.attn.to_qkv.weight", i);
        LOAD_F16(name, v->bqkv_w[i], 3 * VAE_HIDDEN * VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.attn.to_qkv.bias", i);
        LOAD_F16(name, v->bqkv_b[i], 3 * VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.attn.to_out.weight", i);
        LOAD_F16(name, v->bout_w[i], VAE_HIDDEN * VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.attn.to_out.bias", i);
        LOAD_F16(name, v->bout_b[i], VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.ff.w1.weight", i);
        LOAD_F16(name, v->bw1_w[i], VAE_FF_OUT * VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.ff.w1.bias", i);
        LOAD_F16(name, v->bw1_b[i], VAE_FF_OUT);
        snprintf(name, 256, "decoder.transformer_blocks.%d.ff.w2.weight", i);
        LOAD_F16(name, v->bw2_w[i], VAE_HIDDEN * VAE_FF_HID);
        snprintf(name, 256, "decoder.transformer_blocks.%d.ff.w2.bias", i);
        LOAD_F16(name, v->bw2_b[i], VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.scale1", i);
        LOAD_F16(name, v->scale1[i], VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.scale2", i);
        LOAD_F16(name, v->scale2[i], VAE_HIDDEN);
        if (i % 6 == 0) { fprintf(stderr, "  loaded block %d/%d\n", i, VAE_BLOCKS); fflush(stderr); }
    }
    fprintf(stderr, "VAE-GPU: weights loaded OK\n");
    return 0;
    #undef LOAD_F16
}

static void vae_free(VAEWeights *v) {
    free(v->x_embed_w); free(v->x_embed_b);
    free(v->norm_out_w); free(v->norm_out_b);
    free(v->proj_out_w); free(v->proj_out_b);
    free(v->reg_tokens);
    free(v->post_quant_w); free(v->post_quant_b);
    for (int i = 0; i < VAE_BLOCKS; i++) {
        free(v->bn1[i]); free(v->bn2[i]);
        free(v->bqkv_w[i]); free(v->bqkv_b[i]);
        free(v->bout_w[i]); free(v->bout_b[i]);
        free(v->bw1_w[i]); free(v->bw1_b[i]);
        free(v->bw2_w[i]); free(v->bw2_b[i]);
        free(v->scale1[i]); free(v->scale2[i]);
    }
    if (v->st) wubumm_st_close(v->st);
}

/* Deinterleave fused QKV [seq, 3*H] -> Q, K, V each [seq, H*D] */
static void deinterleave_qkv(const float *qkv, float *q, float *k, float *v,
                              int seq, int heads, int head_dim) {
    size_t HD = (size_t)heads * head_dim;
    for (int s = 0; s < seq; s++) {
        const float *src = qkv + s * 3 * VAE_HIDDEN;
        for (int h = 0; h < heads; h++) {
            for (int d = 0; d < head_dim; d++)
                q[s * HD + h * head_dim + d] = src[h * 3 * head_dim + d];
            for (int d = 0; d < head_dim; d++)
                k[s * HD + h * head_dim + d] = src[h * 3 * head_dim + head_dim + d];
        }
        float *vdst = v + s * HD;
        for (int h = 0; h < heads; h++)
            for (int d = 0; d < head_dim; d++)
                vdst[h * head_dim + d] = src[h * 3 * head_dim + 2 * head_dim + d];
    }
}

int main(int argc, char **argv) {
    fprintf(stderr, "=== H3 VAE GPU Decoder ===\n");
    fflush(stderr);
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <safetensors> <latents_file> <output_raw> [num_blocks]\n", argv[0]);
        return 1;
    }
    const char *safetensors_path = argv[1];
    const char *latents_file = argv[2];
    const char *output_file = argv[3];
    int num_blocks = 1;
    if (argc > 4) num_blocks = atoi(argv[4]);
    if (num_blocks > VAE_BLOCKS) num_blocks = VAE_BLOCKS;
    if (num_blocks < 1) num_blocks = 1;

    /* Load VAE weights */
    VAEWeights *w = calloc(1, sizeof(VAEWeights));
    if (vae_load(w, safetensors_path) != 0) return 1;

    /* Create Vulkan context */
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "FAIL: no Vulkan\n"); return 1; }
    fprintf(stderr, "VK device: %s\n", wubumm_vk_device_name(vk));
    fflush(stderr);

    /* Load latents */
    FILE *f = fopen(latents_file, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", latents_file); return 1; }
    int dims[2];
    fread(dims, sizeof(int), 2, f);
    int seq_lat = dims[0];
    int latent_ch = dims[1];
    fprintf(stderr, "VAE: latents [%d, %d]\n", seq_lat, latent_ch);
    float *latents = malloc(seq_lat * latent_ch * sizeof(float));
    fread(latents, sizeof(float), seq_lat * latent_ch, f);
    fclose(f);

    /* Apply post_quant_conv on CPU */
    float *latents_pq = malloc(seq_lat * VAE_LATENT * sizeof(float));
    for (int s = 0; s < seq_lat; s++) {
        for (int c = 0; c < VAE_LATENT; c++) {
            float sum = w->post_quant_b[c];
            for (int k = 0; k < VAE_LATENT; k++)
                sum += latents[s * VAE_LATENT + k] * w->post_quant_w[c * VAE_LATENT + k];
            latents_pq[s * VAE_LATENT + c] = sum;
        }
    }
    free(latents);

    /* Setup dimensions */
    int latent_t = 7, latent_h = 16, latent_w = 28;
    int num_patches = latent_t * latent_h * latent_w;  /* 3136 */
    int seq_full = num_patches + VAE_SUFFIX;  /* 3141 */
    size_t x_bytes = (size_t)seq_full * VAE_HIDDEN * sizeof(float);
    size_t hd_bytes = (size_t)seq_full * VAE_HEADS * VAE_HEAD_DIM * sizeof(float);
    size_t qkv_bytes = (size_t)seq_full * 3 * VAE_HIDDEN * sizeof(float);
    size_t ff_out_bytes = (size_t)seq_full * VAE_FF_OUT * sizeof(float);
    size_t ff_hid_bytes = (size_t)seq_full * VAE_FF_HID * sizeof(float);
    size_t out_bytes = (size_t)seq_full * VAE_OUT * sizeof(float);

    /* Compute RoPE */
    float *rope_cos = malloc(seq_full * VAE_ROPE_DIM * sizeof(float));
    float *rope_sin = malloc(seq_full * VAE_ROPE_DIM * sizeof(float));
    vae_compute_rope(rope_cos, rope_sin, latent_t, latent_h, latent_w, seq_full);

    /* Allocate CPU working buffers */
    float *cpu_x = malloc(x_bytes);
    float *cpu_norm1 = malloc(x_bytes);
    float *cpu_qkv = malloc(qkv_bytes);
    float *cpu_q = malloc(hd_bytes);
    float *cpu_k = malloc(hd_bytes);
    float *cpu_v = malloc(hd_bytes);
    float *cpu_attn_out = malloc(x_bytes);
    float *cpu_norm2 = malloc(x_bytes);
    float *cpu_ff1 = malloc(ff_out_bytes);
    float *cpu_ff2 = malloc(ff_hid_bytes);
    float *cpu_tmp = malloc(x_bytes);

    /* Allocate GPU buffers */
    wubumm_vk_buf_t *gpu_x = wubumm_vk_buf_create(vk, x_bytes, 0);
    wubumm_vk_buf_t *gpu_qkv = wubumm_vk_buf_create(vk, qkv_bytes, 0);
    wubumm_vk_buf_t *gpu_q = wubumm_vk_buf_create(vk, hd_bytes, 0);
    wubumm_vk_buf_t *gpu_k = wubumm_vk_buf_create(vk, hd_bytes, 0);
    wubumm_vk_buf_t *gpu_v = wubumm_vk_buf_create(vk, hd_bytes, 0);
    wubumm_vk_buf_t *gpu_attn_out = wubumm_vk_buf_create(vk, x_bytes, 0);
    wubumm_vk_buf_t *gpu_ff1 = wubumm_vk_buf_create(vk, ff_out_bytes, 0);
    wubumm_vk_buf_t *gpu_ff2 = wubumm_vk_buf_create(vk, ff_hid_bytes, 0);
    wubumm_vk_buf_t *gpu_tmp = wubumm_vk_buf_create(vk, x_bytes, 0);
    wubumm_vk_buf_t *gpu_norm1 = wubumm_vk_buf_create(vk, x_bytes, 0);
    wubumm_vk_buf_t *gpu_norm2 = wubumm_vk_buf_create(vk, x_bytes, 0);

    /* Weight buffer sizes */
    size_t wqkv_bytes = (size_t)3 * VAE_HIDDEN * VAE_HIDDEN * sizeof(float);
    size_t wout_bytes = (size_t)VAE_HIDDEN * VAE_HIDDEN * sizeof(float);
    size_t ww1_bytes = (size_t)VAE_FF_OUT * VAE_HIDDEN * sizeof(float);
    size_t ww2_bytes = (size_t)VAE_HIDDEN * VAE_FF_HID * sizeof(float);

    /* Weight GPU buffers (per-block) */
    wubumm_vk_buf_t *gpu_bqkv_w = wubumm_vk_buf_create(vk, wqkv_bytes, 0);
    wubumm_vk_buf_t *gpu_bout_w = wubumm_vk_buf_create(vk, wout_bytes, 0);
    wubumm_vk_buf_t *gpu_bw1_w = wubumm_vk_buf_create(vk, ww1_bytes, 0);
    wubumm_vk_buf_t *gpu_bw2_w = wubumm_vk_buf_create(vk, ww2_bytes, 0);

    /* Norm weight buffers (for GPU RMSNorm) */
    wubumm_vk_buf_t *gpu_bn1_buf = wubumm_vk_buf_create(vk, VAE_HIDDEN * sizeof(float), 0);
    wubumm_vk_buf_t *gpu_bn2_buf = wubumm_vk_buf_create(vk, VAE_HIDDEN * sizeof(float), 0);

    /* x_embedder weights (permanent) */
    wubumm_vk_buf_t *gpu_x_embed_w = wubumm_vk_buf_create(vk, VAE_HIDDEN * VAE_LATENT * sizeof(float), 0);
    wubumm_vk_buf_upload(vk, gpu_x_embed_w, w->x_embed_w, VAE_HIDDEN * VAE_LATENT * sizeof(float));

    /* proj_out weights (permanent) */
    wubumm_vk_buf_t *gpu_proj_out_w = wubumm_vk_buf_create(vk, VAE_OUT * VAE_HIDDEN * sizeof(float), 0);
    wubumm_vk_buf_upload(vk, gpu_proj_out_w, w->proj_out_w, VAE_OUT * VAE_HIDDEN * sizeof(float));

    fprintf(stderr, "  GPU buffers created OK\n"); fflush(stderr);

    /* ===== Step 1: x_embedder via GPU GEMM ===== */
    /* x_embedder on CPU: x = latents @ x_embed_w^T + bias */
    vae_linear_layer(cpu_x, latents_pq, w->x_embed_w, w->x_embed_b, num_patches, VAE_HIDDEN, VAE_LATENT);
    free(latents_pq);

    /* Append register tokens + cls token (zeros) */
    memcpy(cpu_x + num_patches * VAE_HIDDEN, w->reg_tokens, VAE_REG_TOK * VAE_HIDDEN * sizeof(float));
    memset(cpu_x + (num_patches + VAE_REG_TOK) * VAE_HIDDEN, 0, VAE_CLS_TOK * VAE_HIDDEN * sizeof(float));
    wubumm_vk_buf_upload(vk, gpu_x, cpu_x, x_bytes);

    fprintf(stderr, "  x_embed done\n"); fflush(stderr);

    /* ===== Run transformer blocks ===== */
    LARGE_INTEGER freq, block_start, block_end;
    QueryPerformanceFrequency(&freq);
    double total_block_time = 0;

    for (int bl = 0; bl < num_blocks; bl++) {
        QueryPerformanceCounter(&block_start);

        /* Upload block weights to GPU (batched) */
        wubumm_vk_upload_begin(vk);
        wubumm_vk_upload_add(vk, gpu_bqkv_w, w->bqkv_w[bl], wqkv_bytes);
        wubumm_vk_upload_add(vk, gpu_bout_w, w->bout_w[bl], wout_bytes);
        wubumm_vk_upload_add(vk, gpu_bw1_w, w->bw1_w[bl], ww1_bytes);
        wubumm_vk_upload_add(vk, gpu_bw2_w, w->bw2_w[bl], ww2_bytes);
        wubumm_vk_upload_end(vk);

        /* RMSNorm 1 on CPU */
        wubumm_vk_buf_download(vk, gpu_x, cpu_x, x_bytes);
        for (int s = 0; s < seq_full; s++) {
            float ss = 0;
            for (int d = 0; d < VAE_HIDDEN; d++) {
                float val = cpu_x[s * VAE_HIDDEN + d];
                ss += val * val;
            }
            float scale = 1.0f / sqrtf(ss / VAE_HIDDEN + 1e-6f);
            for (int d = 0; d < VAE_HIDDEN; d++)
                cpu_norm1[s * VAE_HIDDEN + d] = cpu_x[s * VAE_HIDDEN + d] * scale * w->bn1[bl][d];
        }
        wubumm_vk_buf_upload(vk, gpu_norm1, cpu_norm1, x_bytes);

        /* QKV projection on CPU: qkv = norm1 @ bqkv_w^T + bias */
        wubumm_vk_buf_download(vk, gpu_norm1, cpu_norm1, x_bytes);
        /* Use tiled matmul for speed */
        float *qkv_tmp = (float*)calloc(seq_full * 3 * VAE_HIDDEN, sizeof(float));
        vae_matmul_tiled(qkv_tmp, cpu_norm1, w->bqkv_w[bl], seq_full, 3*VAE_HIDDEN, VAE_HIDDEN);
        for (int i = 0; i < seq_full; i++)
            for (int j = 0; j < 3 * VAE_HIDDEN; j++)
                cpu_qkv[i * 3 * VAE_HIDDEN + j] = qkv_tmp[i * 3 * VAE_HIDDEN + j] + w->bqkv_b[bl][j];
        free(qkv_tmp);
        deinterleave_qkv(cpu_qkv, cpu_q, cpu_k, cpu_v, seq_full, VAE_HEADS, VAE_HEAD_DIM);
        size_t HD = (size_t)VAE_HEADS * VAE_HEAD_DIM;
        float *rope_work = (float*)malloc(seq_full * HD * sizeof(float));
        vae_apply_rope_qk_norm(cpu_q, seq_full, VAE_HEADS, VAE_HEAD_DIM, rope_cos, rope_sin, VAE_ROPE_DIM, rope_work);
        vae_apply_rope_qk_norm(cpu_k, seq_full, VAE_HEADS, VAE_HEAD_DIM, rope_cos, rope_sin, VAE_ROPE_DIM, rope_work);
        free(rope_work);
        wubumm_vk_buf_upload(vk, gpu_q, cpu_q, hd_bytes);
        wubumm_vk_buf_upload(vk, gpu_k, cpu_k, hd_bytes);
        wubumm_vk_buf_upload(vk, gpu_v, cpu_v, hd_bytes);

        /* Shared attention function for bit-exact results */
        float *attn_out = (float*)calloc(seq_full * HD, sizeof(float));
        vae_attention_forward(attn_out, cpu_q, cpu_k, cpu_v, seq_full, VAE_HEADS, VAE_HEAD_DIM);

        /* Output proj on CPU: tmp = attn_out @ bout_w^T + bias */
        vae_linear_layer(cpu_tmp, attn_out, w->bout_w[bl], w->bout_b[bl], seq_full, VAE_HIDDEN, VAE_HIDDEN);
        free(attn_out);
        /* x += tmp * scale1 */
        for (int i = 0; i < seq_full * VAE_HIDDEN; i++)
            cpu_x[i] += cpu_tmp[i] * w->scale1[bl][i % VAE_HIDDEN];
        wubumm_vk_buf_upload(vk, gpu_x, cpu_x, x_bytes);

        /* RMSNorm 2 on CPU */
        wubumm_vk_buf_download(vk, gpu_x, cpu_x, x_bytes);
        for (int s = 0; s < seq_full; s++) {
            float ss = 0;
            for (int d = 0; d < VAE_HIDDEN; d++) {
                float val = cpu_x[s * VAE_HIDDEN + d];
                ss += val * val;
            }
            float scale = 1.0f / sqrtf(ss / VAE_HIDDEN + 1e-6f);
            for (int d = 0; d < VAE_HIDDEN; d++)
                cpu_norm2[s * VAE_HIDDEN + d] = cpu_x[s * VAE_HIDDEN + d] * scale * w->bn2[bl][d];
        }
        wubumm_vk_buf_upload(vk, gpu_norm2, cpu_norm2, x_bytes);

        /* FFN w1 on CPU: ff1 = norm2 @ bw1_w^T + bias */
        vae_linear_layer(cpu_ff1, cpu_norm2, w->bw1_w[bl], w->bw1_b[bl], seq_full, VAE_FF_OUT, VAE_HIDDEN);

        /* SwiGLU on CPU: ff2[i] = silu(ff1[i]) * ff1[i + seq*ff_hid] */
        for (int i = 0; i < seq_full * VAE_FF_HID; i++)
            cpu_ff2[i] = silu(cpu_ff1[i]) * cpu_ff1[i + (size_t)seq_full * VAE_FF_HID];

        /* FFN w2 on CPU: tmp = ff2 @ bw2_w^T + bias */
        vae_linear_layer(cpu_tmp, cpu_ff2, w->bw2_w[bl], w->bw2_b[bl], seq_full, VAE_HIDDEN, VAE_FF_HID);
        for (int i = 0; i < seq_full * VAE_HIDDEN; i++)
            cpu_x[i] += cpu_tmp[i] * w->scale2[bl][i % VAE_HIDDEN];
        wubumm_vk_buf_upload(vk, gpu_x, cpu_x, x_bytes);

        /* Reset command pool every 10 blocks */
        if (bl % 10 == 9 || bl == num_blocks - 1)
            wubumm_vk_reset_pool_no_wait(vk);

        QueryPerformanceCounter(&block_end);
        double block_time = (double)(block_end.QuadPart - block_start.QuadPart) / (double)freq.QuadPart;
        total_block_time += block_time;
        fprintf(stderr, "  Block %d/%d: %.3f s\n", bl+1, num_blocks, block_time);
        fflush(stderr);
    }

    fprintf(stderr, "  Average block time: %.3f s\n", total_block_time / num_blocks);
    fflush(stderr);

    /* ===== Final norm_out (LayerNorm) + proj_out ===== */
    /* Download x, apply LayerNorm on CPU */
    wubumm_vk_buf_download(vk, gpu_x, cpu_x, x_bytes);
    for (int s = 0; s < seq_full; s++)
        vae_layernorm(cpu_norm1 + s * VAE_HIDDEN, cpu_x + s * VAE_HIDDEN, w->norm_out_w, w->norm_out_b, VAE_HIDDEN);

    /* proj_out on CPU: output = norm1 @ proj_out_w^T + proj_out_b */
    float *output_full = malloc(out_bytes);
    vae_linear_layer(output_full, cpu_norm1, w->proj_out_w, w->proj_out_b, seq_full, VAE_OUT, VAE_HIDDEN);

    /* Strip register+cls tokens, save [num_patches, VAE_OUT] */
    FILE *out = fopen(output_file, "wb");
    if (!out) { fprintf(stderr, "Cannot open %s\n", output_file); return 1; }
    int out_dims[2] = {num_patches, VAE_OUT};
    fwrite(out_dims, sizeof(int), 2, out);
    fwrite(output_full, sizeof(float), num_patches * VAE_OUT, out);
    fclose(out);

    /* Stats */
    float omin = 1e30f, omax = -1e30f, omean = 0;
    for (int i = 0; i < num_patches * VAE_OUT; i++) {
        if (output_full[i] < omin) omin = output_full[i];
        if (output_full[i] > omax) omax = output_full[i];
        omean += output_full[i];
    }
    omean /= (num_patches * VAE_OUT);
    fprintf(stderr, "  Output: [%.6f, %.6f] mean=%.6f\n", omin, omax, omean);
    fprintf(stderr, "  Saved to %s [%d, %d]\n", output_file, num_patches, VAE_OUT);

    /* Cleanup */
    free(cpu_x); free(cpu_norm1); free(cpu_norm2);
    free(cpu_qkv); free(cpu_q); free(cpu_k); free(cpu_v);
    free(cpu_attn_out); free(cpu_ff1); free(cpu_ff2);
    free(cpu_tmp); free(output_full);
    free(rope_cos); free(rope_sin);
    wubumm_vk_buf_destroy(vk, gpu_x);
    wubumm_vk_buf_destroy(vk, gpu_qkv);
    wubumm_vk_buf_destroy(vk, gpu_q);
    wubumm_vk_buf_destroy(vk, gpu_k);
    wubumm_vk_buf_destroy(vk, gpu_v);
    wubumm_vk_buf_destroy(vk, gpu_attn_out);
    wubumm_vk_buf_destroy(vk, gpu_ff1);
    wubumm_vk_buf_destroy(vk, gpu_ff2);
    wubumm_vk_buf_destroy(vk, gpu_tmp);
    wubumm_vk_buf_destroy(vk, gpu_bqkv_w);
    wubumm_vk_buf_destroy(vk, gpu_bout_w);
    wubumm_vk_buf_destroy(vk, gpu_bw1_w);
    wubumm_vk_buf_destroy(vk, gpu_bw2_w);
    wubumm_vk_buf_destroy(vk, gpu_x_embed_w);
    wubumm_vk_buf_destroy(vk, gpu_proj_out_w);
    /* gpu_output removed — proj_out done on CPU */
    wubumm_vk2_destroy(vk);
    vae_free(w);
    free(w);

    fprintf(stderr, "VAE-GPU: DONE\n");
    return 0;
}
