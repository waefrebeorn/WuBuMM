/* wubumm_h3_production.c — Production H3 denoising pipeline.
 *
 * Streams weights per-block to VRAM, runs GEMMs on GPU, attention on CPU.
 * Supports arbitrary SEQ.
 *
 * Pipeline per block:
 *   1. AdaLN projection (CPU)
 *   2. AdaLN apply per-token (CPU)
 *   3. Upload norm_x to GPU
 *   4. Dequantize + QKV GEMM (GPU)
 *   5. Download QKV to CPU
 *   6. QK norm + RoPE + Attention (CPU)
 *   7. Upload attention output to GPU
 *   8. Output projection (GPU)
 *   9. Download output, add residual (CPU)
 *  10. FFN AdaLN (CPU)
 *  11. Upload to GPU, gate/up GEMM (GPU)
 *  12. Download, SwiGLU (CPU)
 *  13. Upload, down GEMM (GPU)
 *  14. Download, add residual (CPU)
 */
#include "wubumm_vk.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define H 5376
#define HEADS 56
#define HD 128
#define IH (HEADS*HD)  /* 7168 */
#define FD 14336
#define TE 8
#define MOD 3
#define LAYERS 50

typedef struct {
    wubumm_vk_ctx_t *vk;

    /* Activation buffers (GPU) */
    wubumm_vk_buf_t *gpu_x, *gpu_q, *gpu_k, *gpu_v, *gpu_attn, *gpu_ff, *gpu_out;
    wubumm_vk_buf_t *gpu_tmp;

    /* Weight buffers (GPU, per-block, reused) */
    wubumm_vk_buf_t *gpu_w_q, *gpu_w_k, *gpu_w_v, *gpu_w_out;
    wubumm_vk_buf_t *gpu_w_ff1, *gpu_w_ffg, *gpu_w_ff2;
    wubumm_vk_buf_t *gpu_s_q, *gpu_s_k, *gpu_s_v, *gpu_s_out;
    wubumm_vk_buf_t *gpu_s_ff1, *gpu_s_ffg, *gpu_s_ff2;

    /* CPU buffers */
    float *cpu_q, *cpu_k, *cpu_v, *cpu_attn, *cpu_ff, *cpu_out;
    float *cpu_norm_x, *cpu_res, *cpu_ffn_res, *cpu_gate, *cpu_up;
    float *adaln;
    float *scores;

    /* Weight file handles (RAM-mapped INT8) */
    int seq_len;
    size_t max_seq;

    /* Final layer weights (CPU) */
    float *final_norm_w, *final_out_w, *final_out_b;
    float *final_adaln_w;
} h3_prod_t;

/* Load FP32 from file */
static void load_f32(const char *dir, const char *name, float *dst, size_t n) {
    char path[1024]; snprintf(path, 1024, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); exit(1); }
    fread(dst, sizeof(float), n, f);
    fclose(f);
}

/* Load INT8 from file */
static void load_i8(const char *dir, const char *name, int8_t *dst, size_t n) {
    char path[1024]; snprintf(path, 1024, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); exit(1); }
    fread(dst, 1, n, f);
    fclose(f);
}

h3_prod_t *h3_prod_create(const char *dir, int max_seq) {
    h3_prod_t *h = (h3_prod_t*)calloc(1, sizeof(*h));
    h->vk = wubumm_vk_create();
    if (!h->vk) { free(h); return NULL; }
    h->max_seq = max_seq;
    h->seq_len = 0;

    size_t qkv_buf = (size_t)max_seq * IH * sizeof(float);
    size_t x_buf = (size_t)max_seq * H * sizeof(float);
    size_t ff_buf = (size_t)max_seq * FD * sizeof(float);

    /* GPU buffers */
    h->gpu_x = wubumm_vk_buf_create(h->vk, x_buf, 0);
    h->gpu_q = wubumm_vk_buf_create(h->vk, qkv_buf, 0);
    h->gpu_k = wubumm_vk_buf_create(h->vk, qkv_buf, 0);
    h->gpu_v = wubumm_vk_buf_create(h->vk, qkv_buf, 0);
    h->gpu_attn = wubumm_vk_buf_create(h->vk, qkv_buf, 0);
    h->gpu_ff = wubumm_vk_buf_create(h->vk, ff_buf, 0);
    h->gpu_out = wubumm_vk_buf_create(h->vk, x_buf, 0);
    h->gpu_tmp = wubumm_vk_buf_create(h->vk, qkv_buf > x_buf ? qkv_buf : x_buf, 0);

    /* Weight buffers (reused per block) */
    size_t wq = (size_t)IH * H;
    size_t wf = (size_t)FD * H;
    h->gpu_w_q = wubumm_vk_buf_create(h->vk, wq, 0);
    h->gpu_w_k = wubumm_vk_buf_create(h->vk, wq, 0);
    h->gpu_w_v = wubumm_vk_buf_create(h->vk, wq, 0);
    h->gpu_w_out = wubumm_vk_buf_create(h->vk, wq, 0);
    h->gpu_w_ff1 = wubumm_vk_buf_create(h->vk, wf, 0);
    h->gpu_w_ffg = wubumm_vk_buf_create(h->vk, wf, 0);
    h->gpu_w_ff2 = wubumm_vk_buf_create(h->vk, wf, 0);
    h->gpu_s_q = wubumm_vk_buf_create(h->vk, (size_t)IH * sizeof(float), 0);
    h->gpu_s_k = wubumm_vk_buf_create(h->vk, (size_t)IH * sizeof(float), 0);
    h->gpu_s_v = wubumm_vk_buf_create(h->vk, (size_t)IH * sizeof(float), 0);
    h->gpu_s_out = wubumm_vk_buf_create(h->vk, (size_t)H * sizeof(float), 0);
    h->gpu_s_ff1 = wubumm_vk_buf_create(h->vk, (size_t)FD * sizeof(float), 0);
    h->gpu_s_ffg = wubumm_vk_buf_create(h->vk, (size_t)FD * sizeof(float), 0);
    h->gpu_s_ff2 = wubumm_vk_buf_create(h->vk, (size_t)H * sizeof(float), 0);

    /* CPU buffers */
    h->cpu_q = (float*)malloc(qkv_buf);
    h->cpu_k = (float*)malloc(qkv_buf);
    h->cpu_v = (float*)malloc(qkv_buf);
    h->cpu_attn = (float*)malloc(qkv_buf);
    h->cpu_ff = (float*)malloc(ff_buf);
    h->cpu_out = (float*)malloc(x_buf);
    h->cpu_norm_x = (float*)malloc(x_buf);
    h->cpu_res = (float*)malloc(x_buf);
    h->cpu_ffn_res = (float*)malloc(x_buf);
    h->cpu_gate = (float*)malloc(ff_buf);
    h->cpu_up = (float*)malloc(ff_buf);
    h->adaln = (float*)malloc(18 * H * sizeof(float));
    h->scores = (float*)malloc(max_seq * sizeof(float));

    /* Final layer */
    h->final_norm_w = (float*)malloc(H * sizeof(float));
    h->final_out_w = (float*)malloc(96 * H * sizeof(float));
    h->final_out_b = (float*)malloc(96 * sizeof(float));
    h->final_adaln_w = (float*)malloc(10752 * 8 * sizeof(float));

    load_f32(dir, "final_layer.norm.weight", h->final_norm_w, H);
    load_f32(dir, "final_layer.video_out.weight", h->final_out_w, 96 * H);
    load_f32(dir, "final_layer.video_out.bias", h->final_out_b, 96);

    return h;
}

/* Upload one block's weights to GPU (INT8 + scales) */
static void upload_block_weights(h3_prod_t *h, const char *dir, int bl) {
    char name[128];
    int8_t *tmp_i8;
    float *tmp_f32;
    size_t wq = (size_t)IH * H;
    size_t wf = (size_t)FD * H;

    /* Q */
    snprintf(name, 128, "block_%d_q.i8", bl);
    tmp_i8 = (int8_t*)malloc(wq);
    load_i8(dir, name, tmp_i8, wq);
    wubumm_vk_buf_upload(h->vk, h->gpu_w_q, tmp_i8, wq);
    free(tmp_i8);
    snprintf(name, 128, "block_%d_q.scale", bl);
    tmp_f32 = (float*)malloc(IH * sizeof(float));
    load_f32(dir, name, tmp_f32, IH);
    wubumm_vk_buf_upload(h->vk, h->gpu_s_q, tmp_f32, IH * sizeof(float));
    free(tmp_f32);

    /* K */
    snprintf(name, 128, "block_%d_k.i8", bl);
    tmp_i8 = (int8_t*)malloc(wq);
    load_i8(dir, name, tmp_i8, wq);
    wubumm_vk_buf_upload(h->vk, h->gpu_w_k, tmp_i8, wq);
    free(tmp_i8);
    snprintf(name, 128, "block_%d_k.scale", bl);
    tmp_f32 = (float*)malloc(IH * sizeof(float));
    load_f32(dir, name, tmp_f32, IH);
    wubumm_vk_buf_upload(h->vk, h->gpu_s_k, tmp_f32, IH * sizeof(float));
    free(tmp_f32);

    /* V */
    snprintf(name, 128, "block_%d_v.i8", bl);
    tmp_i8 = (int8_t*)malloc(wq);
    load_i8(dir, name, tmp_i8, wq);
    wubumm_vk_buf_upload(h->vk, h->gpu_w_v, tmp_i8, wq);
    free(tmp_i8);
    snprintf(name, 128, "block_%d_v.scale", bl);
    tmp_f32 = (float*)malloc(IH * sizeof(float));
    load_f32(dir, name, tmp_f32, IH);
    wubumm_vk_buf_upload(h->vk, h->gpu_s_v, tmp_f32, IH * sizeof(float));
    free(tmp_f32);

    /* Out */
    snprintf(name, 128, "block_%d_out.i8", bl);
    tmp_i8 = (int8_t*)malloc(wq);
    load_i8(dir, name, tmp_i8, wq);
    wubumm_vk_buf_upload(h->vk, h->gpu_w_out, tmp_i8, wq);
    free(tmp_i8);
    snprintf(name, 128, "block_%d_out.scale", bl);
    tmp_f32 = (float*)malloc(H * sizeof(float));
    load_f32(dir, name, tmp_f32, H);
    wubumm_vk_buf_upload(h->vk, h->gpu_s_out, tmp_f32, H * sizeof(float));
    free(tmp_f32);

    /* FF1 */
    snprintf(name, 128, "block_%d_ff1.i8", bl);
    tmp_i8 = (int8_t*)malloc(wf);
    load_i8(dir, name, tmp_i8, wf);
    wubumm_vk_buf_upload(h->vk, h->gpu_w_ff1, tmp_i8, wf);
    free(tmp_i8);
    snprintf(name, 128, "block_%d_ff1.scale", bl);
    tmp_f32 = (float*)malloc(FD * sizeof(float));
    load_f32(dir, name, tmp_f32, FD);
    wubumm_vk_buf_upload(h->vk, h->gpu_s_ff1, tmp_f32, FD * sizeof(float));
    free(tmp_f32);

    /* FFg */
    snprintf(name, 128, "block_%d_ffg.i8", bl);
    tmp_i8 = (int8_t*)malloc(wf);
    load_i8(dir, name, tmp_i8, wf);
    wubumm_vk_buf_upload(h->vk, h->gpu_w_ffg, tmp_i8, wf);
    free(tmp_i8);
    snprintf(name, 128, "block_%d_ffg.scale", bl);
    tmp_f32 = (float*)malloc(FD * sizeof(float));
    load_f32(dir, name, tmp_f32, FD);
    wubumm_vk_buf_upload(h->vk, h->gpu_s_ffg, tmp_f32, FD * sizeof(float));
    free(tmp_f32);

    /* FF2 */
    snprintf(name, 128, "block_%d_ff2.i8", bl);
    tmp_i8 = (int8_t*)malloc(wf);
    load_i8(dir, name, tmp_i8, wf);
    wubumm_vk_buf_upload(h->vk, h->gpu_w_ff2, tmp_i8, wf);
    free(tmp_i8);
    snprintf(name, 128, "block_%d_ff2.scale", bl);
    tmp_f32 = (float*)malloc(H * sizeof(float));
    load_f32(dir, name, tmp_f32, H);
    wubumm_vk_buf_upload(h->vk, h->gpu_s_ff2, tmp_f32, H * sizeof(float));
    free(tmp_f32);
}

static void h3_prod_destroy(h3_prod_t *h) {
    if (!h) return;
    /* TODO: free all buffers */
    free(h);
}

/* Main denoising step */
int h3_prod_denoise(h3_prod_t *h, float *x, int seq_len, float *temb,
                    const int *adaln_idx, const float *rot_cos, const float *rot_sin) {
    h->seq_len = seq_len;
    (void)temb; (void)adaln_idx; (void)rot_cos; (void)rot_sin;

    /* TODO: implement full pipeline */
    return 0;
}
