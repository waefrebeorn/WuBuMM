/*
 * h3vk2_staging_dit.c — H3 DiT with CPU shadow hidden state
 * 
 * Architecture: Keep hidden state in system RAM at all times.
 * GPU is used ONLY for GEMM operations (QKV proj, output proj, FFN).
 * For each GEMM: upload input → dispatch → download result.
 * 
 * This avoids the NVIDIA RTX 2080 SUPER L2 cache coherency bug where
 * vkCmdCopyBuffer reads stale data after DMA writes.
 *
 * Pipeline per block:
 * 1. RMSNorm (CPU)
 * 2. AdaLN modulation (CPU)
 * 3. QKV GEMM (upload → GPU → download)
 * 4. QK norm + RoPE (CPU)
 * 5. Attention (CPU — GQA with 56 Q heads, 8 KV heads)
 * 6. Output projection GEMM (upload → GPU → download)
 * 7. Gated residual (CPU)
 * 8. RMSNorm (CPU)
 * 9. FFN GEMM (upload → GPU → download) x2 (fc1, fc2)
 * 10. Gated residual (CPU)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include "src/wubumm_vk2.h"
#include "src/wubumm_safetensors.h"

#define H 5376
#define HEADS 56
#define KV_HEADS 8
#define HDIM 128
#define INNER (HEADS * HDIM)  /* 7168 */
#define FD (2 * 7168)         /* 14336 = FFN intermediate */
#define LATENT_C 24
#define LATENT_T 7
#define LATENT_H 16
#define LATENT_W 28
#define NUM_PATCHES (LATENT_T * LATENT_H * LATENT_W)  /* 3136 */
#define VIDEO_CH (LATENT_C * 1 * 2 * 2)  /* 96 */
#define LAYERS 50
#define TE 64

/* GEMM shader IDs (must match wubumm_vk2.c registration) */
#define SHADER_GEMM_SIMPLE 20
#define SHADER_ELEMWISE_MUL 8
#define SHADER_ELEMWISE_ADD 9

static inline float gauss_rand(void) {
    static int has_spare = 0;
    static float spare;
    if (has_spare) { has_spare = 0; return spare; }
    has_spare = 1;
    float u1 = (float)(rand() + 1) / (float)(RAND_MAX + 2);
    float u2 = (float)(rand() + 1) / (float)(RAND_MAX + 2);
    float mag = sqrtf(-2.0f * logf(u1));
    spare = mag * cosf(2.0f * M_PI * u2);
    return mag * sinf(2.0f * M_PI * u2);
}

/* RMSNorm: x / rms(x) * weight, eps=1e-5 */
static void rms_norm(float *x, const float *weight, int rows, int cols, float eps) {
    for (int r = 0; r < rows; r++) {
        double ss = 0;
        for (int c = 0; c < cols; c++) { double v = x[r * cols + c]; ss += v * v; }
        float rms = (float)sqrt(ss / cols + eps);
        for (int c = 0; c < cols; c++) x[r * cols + c] = (x[r * cols + c] / rms) * weight[c];
    }
}

/* Elementwise: out = a * b */
static void elem_mul(float *out, const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) out[i] = a[i] * b[i];
}

/* Elementwise: out = a + b */
static void elem_add(float *out, const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) out[i] = a[i] + b[i];
}

/* GEMM: C = A * B^T, A=[M,K], B=[N,K], C=[M,N] */
static void gemm_cpu(float *C, const float *A, const float *B, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float s = 0;
            for (int k = 0; k < K; k++) s += A[i * K + k] * B[j * K + k];
            C[i * N + j] = s;
        }
    }
}

/* Reliable GPU readback: copy from DEVICE_LOCAL to HOST_VISIBLE via shader */
static void gpu_readback(wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *src, wubumm_vk_buf_t *dst_staging, size_t size) {
    uint32_t push[] = {(uint32_t)size};
    wubumm_vk_buf_t *bufs[] = {src, dst_staging};
    uint32_t groups = (uint32_t)((size / sizeof(float) + 255) / 256);
    wubumm_vk_dispatch(vk, 43, bufs, 2, push, 1, groups, 1, 1);
    wubumm_vk_wait(vk);
}

/* Per-block RMS normalization using GPU shader 44 (h3_rmsnorm3) */
static void gpu_rms_normalize(wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *gpu_x, 
                               wubumm_vk_buf_t *gpu_weight, wubumm_vk_buf_t *gpu_out,
                               wubumm_vk_buf_t *gpu_rms_out, int total_tokens, int H,
                               wubumm_vk_buf_t *gpu_rms_weight) {
    /* Apply RMSNorm with target RMS weight */
    uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)H, 0};
    wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_rms_weight, gpu_out};
    wubumm_vk_dispatch(vk, 44, bufs, 3, p, 3, total_tokens, 1, 1);
    wubumm_vk_wait(vk);
}

/* GEMM via GPU: upload A and B, dispatch, keep result on GPU */
static int gemm_gpu_nodownload(wubumm_vk_ctx_t *vk, 
                    wubumm_vk_buf_t *gpu_c, const float *A, const float *B,
                    int M, int N, int K,
                    wubumm_vk_buf_t *gpu_a, wubumm_vk_buf_t *gpu_b) {
    size_t a_bytes = (size_t)M * K * sizeof(float);
    size_t b_bytes = (size_t)N * K * sizeof(float);
    
    /* Upload A and B */
    wubumm_vk_buf_upload(vk, gpu_a, A, a_bytes);
    wubumm_vk_buf_upload(vk, gpu_b, B, b_bytes);
    
    /* Dispatch GEMM shader */
    uint32_t push[] = {(uint32_t)M, (uint32_t)N, (uint32_t)K, 0, 0, 0};
    wubumm_vk_buf_t *bufs[] = {gpu_a, gpu_b, gpu_c};
    int ret = wubumm_vk_dispatch(vk, SHADER_GEMM_SIMPLE, bufs, 3, push, 6, M, N, 1);
    return ret;
}

/* GEMM via GPU: upload A and B, dispatch, download C */
static int gemm_gpu(wubumm_vk_ctx_t *vk, 
                    float *C, const float *A, const float *B,
                    int M, int N, int K,
                    wubumm_vk_buf_t *gpu_a, wubumm_vk_buf_t *gpu_b, wubumm_vk_buf_t *gpu_c) {
    int ret = gemm_gpu_nodownload(vk, gpu_c, A, B, M, N, K, gpu_a, gpu_b);
    if (ret != 0) { fprintf(stderr, "GEMM dispatch failed: %d\n", ret); return ret; }
    size_t c_bytes = (size_t)M * N * sizeof(float);
    wubumm_vk_buf_download(vk, gpu_c, C, c_bytes);
    return 0;
}

/* SiLU activation */
static void silu(float *x, int n) {
    for (int i = 0; i < n; i++) x[i] = x[i] / (1.0f + expf(-x[i]));
}

/* SwiGLU: split x into gate and value, return gate * silu(value) */
static void swiglu(float *out, const float *x, int n) {
    int half = n / 2;
    for (int i = 0; i < half; i++) {
        float gate = x[i];
        float val = x[i + half];
        float silu_val = val / (1.0f + expf(-val));
        out[i] = gate * silu_val;
    }
}

/* GQA attention on CPU */
static void gqa_attention(float *output, const float *q, const float *k, const float *v,
                          int seq_len, int q_heads, int kv_heads, int head_dim) {
    int kv_repeat = q_heads / kv_heads;  /* 56/8 = 7 */
    float scale = 1.0f / sqrtf((float)head_dim);
    
    for (int h = 0; h < q_heads; h++) {
        int kv_h = h / kv_repeat;
        for (int i = 0; i < seq_len; i++) {
            /* Compute attention scores */
            float *scores = malloc(seq_len * sizeof(float));
            if (!scores) { fprintf(stderr, "FAIL: scores malloc\n"); fflush(stderr); return; }
            float max_score = -1e30f;
            for (int j = 0; j < seq_len; j++) {
                float s = 0;
                for (int d = 0; d < head_dim; d++) {
                    s += q[i * q_heads * head_dim + h * head_dim + d] * 
                         k[j * kv_heads * head_dim + kv_h * head_dim + d];
                }
                s *= scale;
                scores[j] = s;
                if (s > max_score) max_score = s;
            }
            /* Softmax */
            float sum = 0;
            for (int j = 0; j < seq_len; j++) {
                scores[j] = expf(scores[j] - max_score);
                sum += scores[j];
            }
            for (int j = 0; j < seq_len; j++) scores[j] /= sum;
            /* Weighted sum of values */
            for (int d = 0; d < head_dim; d++) {
                float out_val = 0;
                for (int j = 0; j < seq_len; j++) {
                    out_val += scores[j] * v[j * kv_heads * head_dim + kv_h * head_dim + d];
                }
                output[i * q_heads * head_dim + h * head_dim + d] = out_val;
            }
            free(scores);
        }
    }
}

/* RoPE: apply rotary embeddings to q and k */
static void apply_rope(float *q, float *k, int seq_len, int heads, int head_dim,
                       const float *cos_sin) {
    /* cos_sin: [seq_len, head_dim] — cos and sin values for each position */
    for (int i = 0; i < seq_len; i++) {
        for (int h = 0; h < heads; h++) {
            for (int d = 0; d < head_dim; d += 2) {
                float cos_val = cos_sin[i * head_dim + d];
                float sin_val = cos_sin[i * head_dim + d + 1];
                int idx_q = i * heads * head_dim + h * head_dim + d;
                int idx_k = i * heads * head_dim + h * head_dim + d;
                float q0 = q[idx_q], q1 = q[idx_q + 1];
                float k0 = k[idx_k], k1 = k[idx_k + 1];
                q[idx_q] = q0 * cos_val - q1 * sin_val;
                q[idx_q + 1] = q0 * sin_val + q1 * cos_val;
                k[idx_k] = k0 * cos_val - k1 * sin_val;
                k[idx_k + 1] = k0 * sin_val + k1 * cos_val;
            }
        }
    }
}

int main(int argc, char **argv) {
    fprintf(stderr, "STARTING h3vk2_staging_dit\n");
    fflush(stderr);
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <dit_weights.safetensors> <steps> [output.bin]\n", argv[0]);
        return 1;
    }
    
    const char *weights_path = argv[1];
    int steps = atoi(argv[2]);
    const char *output_path = argc > 3 ? argv[3] : "build/h3_dit_cpu.bin";
    
    fprintf(stderr, "Initializing Vulkan...\n");
    fflush(stderr);
    /* Initialize Vulkan */
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "Failed to init Vulkan\n"); return 1; }
    fprintf(stderr, "GPU: %s\n", wubumm_vk_device_name(vk));
    fflush(stderr);
    
    /* Load weights */
    fprintf(stderr, "Opening weights: %s\n", weights_path);
    fflush(stderr);
    fprintf(stderr, "About to call wubumm_st_open...\n");
    fflush(stderr);
    wubumm_st_t *st = wubumm_st_open(weights_path);
    fprintf(stderr, "wubumm_st_open returned: %p\n", (void*)st);
    fflush(stderr);
    if (!st) { fprintf(stderr, "Failed to open weights\n"); return 1; }
    fprintf(stderr, "Weights opened OK\n");
    fflush(stderr);
    
    /* Load text embeddings */
    float *text_emb = NULL;
    int text_len = 0;
    /* Try loading from file */
    FILE *f_text = fopen("build/text_embeds_cond.bin", "rb");
    if (!f_text) f_text = fopen("build/text_embeds_raw.bin", "rb");
    if (f_text) {
        /* Read meta */
        FILE *f_meta = fopen("build/text_embeds_raw_meta.txt", "r");
        if (!f_meta) f_meta = fopen("build/text_embeds_cond_meta.txt", "r");
        if (f_meta) {
            char line[256];
            while (fgets(line, sizeof(line), f_meta)) {
                if (strncmp(line, "shape=", 6) == 0) {
                    int dims[3] = {0}; int ndim = 0;
                    char *p = line + 6;
                    while (*p && ndim < 3 && *p != '\r' && *p != '\n') {
                        dims[ndim++] = atoi(p);
                        while (*p && *p != 'x' && *p != '\n' && *p != '\r') p++;
                        if (*p == 'x') p++;
                    }
                    text_len = 1;
                    for (int i = 0; i < ndim - 1; i++) text_len *= dims[i];
                }
            }
            fclose(f_meta);
        }
        if (text_len > 0) {
            /* Read raw [seq, 5120] and apply condition_proj */
            float *raw = malloc((size_t)text_len * 5120 * sizeof(float));
            fread(raw, sizeof(float), (size_t)text_len * 5120, f_text);
            fclose(f_text);
            
            /* Load condition_proj weight */
            float *tw = malloc((size_t)H * 5120 * sizeof(float));
            float *tb = malloc(H * sizeof(float));
            wubumm_st_get_bf16_as_f32(st, "condition_proj.weight", tw, H * 5120);
            wubumm_st_get_bf16_as_f32(st, "condition_proj.bias", tb, H);
            
            text_emb = malloc((size_t)text_len * H * sizeof(float));
            for (int i = 0; i < text_len; i++) {
                for (int j = 0; j < H; j++) {
                    float s = tb[j];
                    for (int k = 0; k < 5120; k++) {
                        s += raw[i * 5120 + k] * tw[j * 5120 + k];
                    }
                    text_emb[i * H + j] = s;
                }
            }
            free(raw); free(tw); free(tb);
            fprintf(stderr, "Loaded text embeddings: %d tokens\n", text_len);
        }
    }
    
    int total_tokens = NUM_PATCHES + text_len;
    size_t x_bytes = (size_t)total_tokens * H * sizeof(float);
    
    /* Allocate GEMM buffers — sized for the largest single GEMM */
    /* Max weight: FFN fc1 = [FD, H] = [14336, 5376] = 294 MB */
    /* Max output: [total_tokens, FD] = [3142, 14336] = 172 MB */
    /* Activation: [total_tokens, H] = [3142, 5376] = 64 MB */
    size_t buf_a_bytes = (size_t)total_tokens * H * sizeof(float);
    size_t buf_b_bytes = (size_t)FD * H * sizeof(float);
    size_t buf_c_bytes = (size_t)total_tokens * FD * sizeof(float);
    
    fprintf(stderr, "Allocating GPU buffers: A=%zu MB, B=%zu MB, C=%zu MB\n",
        buf_a_bytes/1024/1024, buf_b_bytes/1024/1024, buf_c_bytes/1024/1024);
    fflush(stderr);
    
    wubumm_vk_buf_t *gpu_a = wubumm_vk_buf_create(vk, buf_a_bytes, 0);
    fprintf(stderr, "gpu_a created: %p\n", (void*)gpu_a); fflush(stderr);
    if (!gpu_a) { fprintf(stderr, "FAIL: gpu_a\n"); return 1; }
    wubumm_vk_buf_t *gpu_b = wubumm_vk_buf_create(vk, buf_b_bytes, 0);
    fprintf(stderr, "gpu_b created: %p\n", (void*)gpu_b); fflush(stderr);
    if (!gpu_b) { fprintf(stderr, "FAIL: gpu_b\n"); return 1; }
    /* Attention buffers (shader 24: h3_attention_v6) */
    size_t qkv_buf_bytes = (size_t)total_tokens * INNER * sizeof(float);  /* 86 MB */
    size_t attn_out_bytes = (size_t)total_tokens * INNER * sizeof(float);  /* 86 MB */
    wubumm_vk_buf_t *gpu_q_buf = wubumm_vk_buf_create(vk, qkv_buf_bytes, 0);
    fprintf(stderr, "gpu_q_buf created: %p\n", (void*)gpu_q_buf); fflush(stderr);
    wubumm_vk_buf_t *gpu_k_buf = wubumm_vk_buf_create(vk, qkv_buf_bytes, 0);
    fprintf(stderr, "gpu_k_buf created: %p\n", (void*)gpu_k_buf); fflush(stderr);
    wubumm_vk_buf_t *gpu_v_buf = wubumm_vk_buf_create(vk, qkv_buf_bytes, 0);
    fprintf(stderr, "gpu_v_buf created: %p\n", (void*)gpu_v_buf); fflush(stderr);
    wubumm_vk_buf_t *gpu_attn_buf = wubumm_vk_buf_create(vk, attn_out_bytes, 0);
    fprintf(stderr, "gpu_attn_buf created: %p\n", (void*)gpu_attn_buf); fflush(stderr);
    wubumm_vk_buf_t *gpu_c = wubumm_vk_buf_create(vk, buf_c_bytes, 0);
    fprintf(stderr, "gpu_c created: %p\n", (void*)gpu_c); fflush(stderr);
    if (!gpu_c) { fprintf(stderr, "FAIL: gpu_c\n"); return 1; }
    
    /* Initialize noise */
    float *x = calloc((size_t)total_tokens * H, sizeof(float));
    FILE *f_noise = fopen("build/c_noise_input.bin", "rb");
    if (f_noise) {
        /* Noise is stored as [C, T, H, W] = [24, 7, 16, 28] = 75264 floats */
        float raw[24*7*16*28];
        size_t nread = fread(raw, sizeof(float), 24*7*16*28, f_noise);
        fclose(f_noise);
        /* Patchify: [C, T, H, W] -> [T*(H/2)*(W/2), C*2*2] */
        int pidx = 0;
        for (int t = 0; t < 7; t++)
            for (int h = 0; h < 16; h += 2)
                for (int w = 0; w < 28; w += 2) {
                    int idx = 0;
                    for (int c = 0; c < 24; c++)
                        for (int dh = 0; dh < 2; dh++)
                            for (int dw = 0; dw < 2; dw++)
                                x[pidx * H + idx++] = raw[((size_t)c * 7 + t) * 16 * 28 + (h+dh) * 28 + (w+dw)];
                    pidx++;
                }
        fprintf(stderr, "Loaded and patchified noise: %zu elements, %d patches\n", nread, pidx);
    } else {
        srand(42);
        for (int i = 0; i < NUM_PATCHES * VIDEO_CH; i++) x[i] = gauss_rand();
        fprintf(stderr, "Generated noise with gauss_rand()\n");
    }
    
    /* Add text embeddings */
    if (text_emb && text_len > 0) {
        /* Shift video data to make room for text */
        memmove(x + (size_t)text_len * H, x, (size_t)NUM_PATCHES * H * sizeof(float));
        /* Copy text embeddings */
        float text_scale = 0.04f;
        for (int i = 0; i < (size_t)text_len * H; i++) {
            x[i] = text_emb[i] * text_scale;
        }
    }
    
    /* Patch projection: x_video = patches @ patch_w^T + patch_b */
    /* x currently has [NUM_PATCHES, VIDEO_CH] video data at offset text_len*H */
    fprintf(stderr, "Patch projection...\n"); fflush(stderr);
    {
        float *patch_w = malloc((size_t)H * VIDEO_CH * sizeof(float));
        wubumm_st_get_f32_direct(st, "video_patch_proj.weight", patch_w, H * VIDEO_CH);
        float *patch_b = malloc(H * sizeof(float));
        wubumm_st_get_f32_direct(st, "video_patch_proj.bias", patch_b, H);
        
        /* Project video tokens: [NUM_PATCHES, VIDEO_CH] @ [H, VIDEO_CH]^T = [NUM_PATCHES, H] */
        float *video_patches = x + (size_t)text_len * H;
        float *video_projected = malloc((size_t)NUM_PATCHES * H * sizeof(float));
        gemm_gpu(vk, video_projected, video_patches, patch_w, NUM_PATCHES, H, VIDEO_CH, gpu_a, gpu_b, gpu_c);
        
        for (int i = 0; i < NUM_PATCHES; i++)
            for (int j = 0; j < H; j++)
                video_projected[i * H + j] += patch_b[j];
        
        memcpy(x + (size_t)text_len * H, video_projected, (size_t)NUM_PATCHES * H * sizeof(float));
        
        free(video_projected);
        free(patch_w);
        free(patch_b);
        fprintf(stderr, "Patch projection done\n"); fflush(stderr);
    }
    
    fprintf(stderr, "Starting DiT: %d steps, %d blocks, %d tokens\n", steps, LAYERS, total_tokens);
    
    /* Main denoising loop */
    for (int step = 0; step < steps; step++) {
        fprintf(stderr, "Step %d/%d\n", step + 1, steps);
        
        /* Load AdaLN table */
        static float adaln_table[1025 * TE];
        wubumm_st_get_f32_direct(st, "adaln_t_table", adaln_table, 1025 * TE);
        
        /* Compute time embedding (simplified — use step index) */
        float emb[TE];
        int t_idx = (int)((steps - step - 1) * 1024.0 / steps);
        if (t_idx > 1024) t_idx = 1024;
        for (int i = 0; i < TE; i++) emb[i] = adaln_table[t_idx * TE + i];
        
        /* Load adaln_proj weight */
        static float adaln_w[96768 * 8];
        static float adaln_b[96768];
        wubumm_st_get_f32_direct(st, "adaln_proj.linear.weight", adaln_w, 96768 * 8);
        wubumm_st_get_f32_direct(st, "adaln_proj.linear.bias", adaln_b, 96768);
        
        /* Compute AdaLN parameters: 6 groups of (shift, scale, gate) for H dimensions */
        static float adaln_out[96768];
        for (int i = 0; i < 96768; i++) {
            float s = adaln_b[i];
            for (int j = 0; j < 8; j++) s += adaln_w[i * 8 + j] * emb[j];
            adaln_out[i] = s;
        }
        
        /* Block loop */
        for (int bl = 0; bl < LAYERS; bl++) {
            if (bl % 10 == 0) fprintf(stderr, "  Block %d/%d\n", bl + 1, LAYERS);
            fflush(stderr);
            
            /* Load block weights */
            char name[256];
            sprintf(name, "blocks.%d.norm1.weight", bl);
            float norm1_w[H], norm2_w[H];
            wubumm_st_get_bf16_as_f32(st, name, norm1_w, H);
            sprintf(name, "blocks.%d.norm2.weight", bl);
            wubumm_st_get_bf16_as_f32(st, name, norm2_w, H);
            fprintf(stderr, "    Block %d: weights loaded\n", bl); fflush(stderr);
            
            /* QKV weight: [3*INNER, H] INT8 dequantized */
            float *qkv_w = malloc((size_t)3 * INNER * H * sizeof(float));
            sprintf(name, "blocks.%d.attn.qkv_proj.weight", bl);
            float *qkv_i8 = malloc((size_t)3 * INNER * H * sizeof(float));
            fprintf(stderr, "    Block %d: loading QKV...\n", bl); fflush(stderr);
            int ret_qkv = wubumm_st_get_i8_as_f32(st, name, qkv_i8, 3 * INNER * H);
            fprintf(stderr, "    Block %d: QKV load ret=%d\n", bl, ret_qkv); fflush(stderr);
            sprintf(name, "blocks.%d.attn.qkv_proj.weight_scale", bl);
            float qkv_scale[INNER * 3];
            wubumm_st_get_f32_direct(st, name, qkv_scale, INNER * 3);
            fprintf(stderr, "    Block %d: QKV scale loaded\n", bl); fflush(stderr);
            for (int i = 0; i < 3 * INNER; i++)
                for (int j = 0; j < H; j++)
                    qkv_w[i * H + j] = qkv_i8[i * H + j] * qkv_scale[i];
            fprintf(stderr, "    Block %d: QKV dequant done\n", bl); fflush(stderr);
            free(qkv_i8);
            
            /* Output projection weight */
            float *out_w = malloc((size_t)H * INNER * sizeof(float));
            if (!out_w) { fprintf(stderr, "FAIL: out_w malloc\n"); fflush(stderr); return 1; }
            sprintf(name, "blocks.%d.attn.out_proj.weight", bl);
            float *out_i8 = malloc((size_t)H * INNER * sizeof(float));
            if (!out_i8) { fprintf(stderr, "FAIL: out_i8 malloc\n"); fflush(stderr); return 1; }
            fprintf(stderr, "    Block %d: loading out_proj...\n", bl); fflush(stderr);
            wubumm_st_get_i8_as_f32(st, name, out_i8, H * INNER);
            sprintf(name, "blocks.%d.attn.out_proj.weight_scale", bl);
            float out_scale[H];
            wubumm_st_get_f32_direct(st, name, out_scale, H);
            for (int i = 0; i < H; i++)
                for (int j = 0; j < INNER; j++)
                    out_w[i * INNER + j] = out_i8[i * INNER + j] * out_scale[i];
            free(out_i8);
            
            /* FFN weights */
            float *fc1_w = malloc((size_t)FD * H * sizeof(float));
            sprintf(name, "blocks.%d.mlp.fc1.weight", bl);
            float *fc1_i8 = malloc((size_t)FD * H * sizeof(float));
            wubumm_st_get_i8_as_f32(st, name, fc1_i8, FD * H);
            sprintf(name, "blocks.%d.mlp.fc1.weight_scale", bl);
            float fc1_scale[FD];
            wubumm_st_get_f32_direct(st, name, fc1_scale, FD);
            for (int i = 0; i < FD; i++)
                for (int j = 0; j < H; j++)
                    fc1_w[i * H + j] = fc1_i8[i * H + j] * fc1_scale[i];
            free(fc1_i8);
            
            float *fc2_w = malloc((size_t)H * (FD/2) * sizeof(float));
            sprintf(name, "blocks.%d.mlp.fc2.weight", bl);
            float *fc2_i8 = malloc((size_t)H * (FD/2) * sizeof(float));
            wubumm_st_get_i8_as_f32(st, name, fc2_i8, H * (FD/2));
            sprintf(name, "blocks.%d.mlp.fc2.weight_scale", bl);
            float fc2_scale[H];
            wubumm_st_get_f32_direct(st, name, fc2_scale, H);
            for (int i = 0; i < H; i++)
                for (int j = 0; j < FD/2; j++)
                    fc2_w[i * (FD/2) + j] = fc2_i8[i * (FD/2) + j] * fc2_scale[i];
            free(fc2_i8);
            
            /* QK norm weights */
            float q_norm_w[HDIM], k_norm_w[HDIM];
            sprintf(name, "blocks.%d.attn.q_norm.weight", bl);
            wubumm_st_get_bf16_as_f32(st, name, q_norm_w, HDIM);
            sprintf(name, "blocks.%d.attn.k_norm.weight", bl);
            wubumm_st_get_bf16_as_f32(st, name, k_norm_w, HDIM);
            
            /* === ATTENTION BRANCH === */
            /* 1. RMSNorm */
            float *x_normed = malloc(x_bytes);
            memcpy(x_normed, x, x_bytes);
            rms_norm(x_normed, norm1_w, total_tokens, H, 1e-5f);
            
            /* 2. AdaLN modulation: x = x * (1 + scale) + shift */
            /* Extract shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp */
            float *shift_msa = &adaln_out[0 * H];  /* [H] */
            float *scale_msa = &adaln_out[1 * H];
            float *gate_msa = &adaln_out[2 * H];
            float *shift_mlp = &adaln_out[3 * H];
            float *scale_mlp = &adaln_out[4 * H];
            float *gate_mlp = &adaln_out[5 * H];
            
            for (int i = 0; i < total_tokens * H; i++) {
                int row = i / H;
                x_normed[i] = x_normed[i] * (1.0f + scale_msa[i % H]) + shift_msa[i % H];
            }
            
            /* 3. QKV projection: split into Q, K, V to fit in GPU memory */
            /* qkv_w = [3*INNER, H], split into 3 x [INNER, H] */
            float *q = calloc((size_t)total_tokens * INNER, sizeof(float));
            float *k = calloc((size_t)total_tokens * INNER, sizeof(float));
            float *v = calloc((size_t)total_tokens * INNER, sizeof(float));
            
            fprintf(stderr, "    Block %d: QKV GEMM...\n", bl); fflush(stderr);
            /* Q: [tokens, H] @ [INNER, H]^T = [tokens, INNER] */
            gemm_gpu(vk, q, x_normed, qkv_w, total_tokens, INNER, H, gpu_a, gpu_b, gpu_c);
            fprintf(stderr, "    Block %d: Q done\n", bl); fflush(stderr);
            /* K: [tokens, H] @ [INNER, H]^T = [tokens, INNER] */
            gemm_gpu(vk, k, x_normed, qkv_w + (size_t)INNER * H, total_tokens, INNER, H, gpu_a, gpu_b, gpu_c);
            fprintf(stderr, "    Block %d: K done\n", bl); fflush(stderr);
            /* V: [tokens, H] @ [INNER, H]^T = [tokens, INNER] */
            gemm_gpu(vk, v, x_normed, qkv_w + 2 * (size_t)INNER * H, total_tokens, INNER, H, gpu_a, gpu_b, gpu_c);
            fprintf(stderr, "    Block %d: V done\n", bl);
            fprintf(stderr, "    Block %d: AFTER_V\n", bl); fflush(stderr);
            
            /* 4. QK norm + RoPE */
            /* Reshape Q and K for per-head norm: [seq, HEADS, HDIM] */
            fprintf(stderr, "    Block %d: QK norm...\n", bl); fflush(stderr);
            for (int i = 0; i < total_tokens; i++) {
                for (int h = 0; h < HEADS; h++) {
                    /* Q norm */
                    double ss = 0;
                    for (int d = 0; d < HDIM; d++) {
                        float val = q[i * INNER + h * HDIM + d];
                        ss += val * val;
                    }
                    float rms = (float)sqrt(ss / HDIM + 1e-5);
                    for (int d = 0; d < HDIM; d++)
                        q[i * INNER + h * HDIM + d] = (q[i * INNER + h * HDIM + d] / rms) * q_norm_w[d];
                }
                for (int h = 0; h < KV_HEADS; h++) {
                    /* K norm */
                    double ss = 0;
                    for (int d = 0; d < HDIM; d++) {
                        float val = k[i * INNER + h * HDIM + d];
                        ss += val * val;
                    }
                    float rms = (float)sqrt(ss / HDIM + 1e-5);
                    for (int d = 0; d < HDIM; d++)
                        k[i * INNER + h * HDIM + d] = (k[i * INNER + h * HDIM + d] / rms) * k_norm_w[d];
                }
            }
            
            /* RoPE */
            float *cos_sin = malloc((size_t)total_tokens * HDIM * sizeof(float));
            float rope_inv_freq[HDIM/2];
            for (int i = 0; i < HDIM/2; i++)
                rope_inv_freq[i] = 1.0f / powf(10000.0f, (float)i / (HDIM/2));
            for (int n = 0; n < total_tokens; n++) {
                float pos = (n < NUM_PATCHES) ? (float)(n / (LATENT_H * LATENT_W)) : 0.0f;
                for (int f = 0; f < HDIM/2; f++) {
                    float angle = pos * rope_inv_freq[f];
                    cos_sin[n * HDIM + 2*f] = cosf(angle);
                    cos_sin[n * HDIM + 2*f + 1] = sinf(angle);
                }
            }
            apply_rope(q, k, total_tokens, HEADS, HDIM, cos_sin);
            free(cos_sin);
            
            /* Debug: check Q/K/V for NaN */
            {
                int nan_cnt = 0;
                for (int i = 0; i < total_tokens * INNER; i++) {
                    if (isnan(q[i]) || isinf(q[i]) || isnan(k[i]) || isinf(k[i]) || isnan(v[i]) || isinf(v[i]))
                        nan_cnt++;
                }
                fprintf(stderr, "    Block %d: QKV NaN count = %d / %d\n", bl, nan_cnt, total_tokens * INNER);
                fflush(stderr);
                /* Print first few values */
                fprintf(stderr, "    Q[0..2] = %.4f %.4f %.4f\n", q[0], q[1], q[2]);
                fprintf(stderr, "    K[0..2] = %.4f %.4f %.4f\n", k[0], k[1], k[2]);
                fprintf(stderr, "    V[0..2] = %.4f %.4f %.4f\n", v[0], v[1], v[2]);
                fflush(stderr);
            }
            
            fprintf(stderr, "    Block %d: attention...\n", bl); fflush(stderr);
            /* 5. Attention via GPU (shader 24: h3_attention_v6) */
            /* Upload Q, K, V to GPU */
            wubumm_vk_buf_upload(vk, gpu_q_buf, q, qkv_buf_bytes);
            wubumm_vk_buf_upload(vk, gpu_k_buf, k, qkv_buf_bytes);
            wubumm_vk_buf_upload(vk, gpu_v_buf, v, qkv_buf_bytes);
            
            /* Dispatch attention in chunks */
            { int N = total_tokens, chunk_N = 200, n_chunks = (N + chunk_N - 1) / chunk_N;
              for (int c = 0; c < n_chunks; c++) {
                  int sq = c * chunk_N, eq = sq + chunk_N; if (eq > N) eq = N;
                  uint32_t p[] = {(uint32_t)sq, (uint32_t)eq, (uint32_t)HEADS, (uint32_t)HDIM, (uint32_t)INNER, (uint32_t)N};
                  wubumm_vk_buf_t *bufs[] = {gpu_q_buf, gpu_k_buf, gpu_v_buf, gpu_attn_buf};
                  wubumm_vk_dispatch(vk, 24, bufs, 4, p, 6, eq-sq, HEADS, 1);
              }
            }
            
            /* Download attention output */
            float *attn_out = malloc((size_t)total_tokens * INNER * sizeof(float));
            wubumm_vk_buf_download(vk, gpu_attn_buf, attn_out, attn_out_bytes);
            
            /* Debug: check attention output */
            {
                float amin=1e30f, amax=-1e30f; int anan=0;
                for (int i = 0; i < total_tokens * INNER; i++) {
                    if (isnan(attn_out[i]) || isinf(attn_out[i])) anan++;
                    if (attn_out[i] < amin) amin = attn_out[i];
                    if (attn_out[i] > amax) amax = attn_out[i];
                }
                fprintf(stderr, "    Block %d: attn_out range=[%.4f, %.4f], NaN=%d\n", bl, amin, amax, anan);
                fflush(stderr);
            }
            
            fprintf(stderr, "    Block %d: attention done\n", bl); fflush(stderr);
            free(q); free(k); free(v);
            
            /* 6. Output projection */
            float *proj_out = calloc((size_t)total_tokens * H, sizeof(float));
            gemm_gpu(vk, proj_out, attn_out, out_w, total_tokens, H, INNER, gpu_a, gpu_b, gpu_c);
            free(attn_out);
            
            /* 7. Gated residual */
            for (int i = 0; i < total_tokens * H; i++) {
                x[i] = x[i] + gate_msa[i % H] * proj_out[i];
            }
            free(proj_out);
            
            /* === FFN BRANCH === */
            /* 8. RMSNorm */
            memcpy(x_normed, x, x_bytes);
            rms_norm(x_normed, norm2_w, total_tokens, H, 1e-5f);
            
            /* 9. AdaLN modulation for MLP */
            for (int i = 0; i < total_tokens * H; i++) {
                x_normed[i] = x_normed[i] * (1.0f + scale_mlp[i % H]) + shift_mlp[i % H];
            }
            
            /* 10. FFN fc1: [tokens, H] @ [FD, H]^T = [tokens, FD] */
            float *fc1_out = calloc((size_t)total_tokens * FD, sizeof(float));
            gemm_gpu(vk, fc1_out, x_normed, fc1_w, total_tokens, FD, H, gpu_a, gpu_b, gpu_c);
            free(x_normed);
            
            /* 11. SwiGLU */
            swiglu(fc1_out, fc1_out, total_tokens * FD);
            
            /* 12. FFN fc2: [tokens, FD/2] @ [H, FD/2]^T = [tokens, H] */
            float *fc2_out = calloc((size_t)total_tokens * H, sizeof(float));
            gemm_gpu(vk, fc2_out, fc1_out, fc2_w, total_tokens, H, FD/2, gpu_a, gpu_b, gpu_c);
            free(fc1_out);
            
            /* 13. Gated residual */
            for (int i = 0; i < total_tokens * H; i++) {
                x[i] = x[i] + gate_mlp[i % H] * fc2_out[i];
            }
            free(fc2_out);
            
            /* Clamp to prevent growth */
            for (int i = 0; i < total_tokens * H; i++) {
                if (x[i] > 50.0f) x[i] = 50.0f;
                if (x[i] < -50.0f) x[i] = -50.0f;
            }
            
            free(qkv_w);
            free(out_w);
            free(fc1_w);
            free(fc2_w);
        }
        
        /* Euler step (simplified) */
        /* x = x - sigma * x (identity for now) */
    }
    
    /* Final layer: project from H to LATENT_C */
    fprintf(stderr, "Final layer projection...\n"); fflush(stderr);
    {
        float *final_w = malloc((size_t)LATENT_C * H * sizeof(float));
        wubumm_st_get_f32_direct(st, "final_layer.video_out.weight", final_w, LATENT_C * H);
        float *final_b = malloc(LATENT_C * sizeof(float));
        wubumm_st_get_f32_direct(st, "final_layer.video_out.bias", final_b, LATENT_C);
        
        /* Project video tokens: [NUM_PATCHES, H] @ [LATENT_C, H]^T = [NUM_PATCHES, LATENT_C] */
        float *video_h = x + (size_t)text_len * H;
        float *video_out = malloc((size_t)NUM_PATCHES * LATENT_C * sizeof(float));
        gemm_gpu(vk, video_out, video_h, final_w, NUM_PATCHES, LATENT_C, H, gpu_a, gpu_b, gpu_c);
        
        for (int i = 0; i < NUM_PATCHES; i++)
            for (int j = 0; j < LATENT_C; j++)
                video_out[i * LATENT_C + j] += final_b[j];
        
        /* Copy back to x */
        memcpy(x + (size_t)text_len * H, video_out, (size_t)NUM_PATCHES * LATENT_C * sizeof(float));
        
        free(video_out);
        free(final_w);
        free(final_b);
        fprintf(stderr, "Final layer done\n"); fflush(stderr);
    }
    
    /* Save output */
    FILE *fout = fopen(output_path, "wb");
    if (fout) {
        /* Output only video tokens, skip text tokens */
        fwrite(x + (size_t)text_len * H, sizeof(float), (size_t)NUM_PATCHES * LATENT_C, fout);
        fclose(fout);
        fprintf(stderr, "Saved output to %s\n", output_path);
    }
    
    /* Cleanup */
    free(x);
    if (text_emb) free(text_emb);
    wubumm_vk_buf_destroy(vk, gpu_a);
    wubumm_vk_buf_destroy(vk, gpu_b);
    wubumm_vk_buf_destroy(vk, gpu_c);
    wubumm_vk_buf_destroy(vk, gpu_q_buf);
    wubumm_vk_buf_destroy(vk, gpu_k_buf);
    wubumm_vk_buf_destroy(vk, gpu_v_buf);
    wubumm_vk_buf_destroy(vk, gpu_attn_buf);
    wubumm_st_close(st);
    wubumm_vk2_destroy(vk);
    
    return 0;
}
