/*
 * h3vk2_safetensors.c — H3 DiT GPU Pipeline: weights from safetensors checkpoint
 *
 * Loads ALL weights directly from the .safetensors checkpoint file using the
 * wubumm_st_* API. No pre-extracted .f32/.i8 weight files needed.
 *
 * Build: build_h3vk2_st.bat
 * Run:   build\h3vk2_safetensors.exe <safetensors_path> <num_steps>
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "h3vk2_rng.h"
#include <stdint.h>
#include <Windows.h>
#include "wubumm_vk2.h"
#include "wubumm_safetensors.h"
#include "h3vk2_wload.h"

#define H       5376
#define IH      7168
#define FD      14336
#define HEADS   56
#define HDIM    128
#define LAYERS  50
#define TE      8
#define VIDEO_CH 96
#define ADALN_SZ  (6 * H)  /* 32256 */
#define LATENT_C 24

#define LATENT_T    7
#define LATENT_H    16
#define LATENT_W    28
#define NUM_PATCHES (LATENT_T * (LATENT_H/2) * (LATENT_W/2))  /* 784 */

/* Shader IDs from wubumm_vk2.c registry — the id is the registration ORDER in that file's
 * wubumm_vk2_create(). These drifted: 36 used to be the int8 tiled GEMM and is now the 7-buffer
 * SLA attention, so `wubumm_vk_dispatch(..., 36, bufs, 4, ...)` was rejected every block and the
 * DiT ran on stale buffers while still printing DONE. verify_shaders() below gates every id
 * against its registered buffer count at startup. */
#define SHADER_ADALN_MOD     17
#define SHADER_RMSNORM_V2    18
#define SHADER_GEMM_SIMPLE   20
#define SHADER_SWIGLU        21
#define SHADER_H3_ATTN_V6    24
#define SHADER_GEMM_OLD_I8   27   /* INT8 GEMM with scale: C = A * (float(int8)*scale) */
#define SHADER_QK_NORM_ROPE  31   /* GPU QK norm + 3D RoPE: in-place on Q, K buffers */
#define SHADER_SLA_ATTN      36   /* SLA: sparse top-k + linear attention (7 buffers) */
#define SHADER_GEMM_FP16_TC  37   /* FP16 tiled GEMM: C = A * B^T, 16x16 tile */
#define SHADER_GEMM_I8_TILED 38   /* INT8 tiled GEMM with shared memory */
#define SHADER_ELEMWISE_MUL   8
#define SHADER_ELEMWISE_ADD   9

typedef struct { int id; int bufs; const char *name; } shader_expect_t;
static const shader_expect_t g_shader_expect[] = {
    {SHADER_ELEMWISE_MUL,  3, "elementwise_mul"},
    {SHADER_ELEMWISE_ADD,  3, "elementwise_add"},
    {SHADER_ADALN_MOD,     3, "adaln_modulate"},
    {SHADER_RMSNORM_V2,    2, "rmsnorm_v2"},
    {SHADER_GEMM_SIMPLE,   3, "gemm_simple"},
    {SHADER_SWIGLU,        3, "swiglu"},
    {SHADER_H3_ATTN_V6,    4, "h3_attention_v6"},
    {SHADER_GEMM_OLD_I8,   4, "gemm_i8"},
    {SHADER_QK_NORM_ROPE,  3, "h3_qknorm_rope_v6"},
    {SHADER_SLA_ATTN,      7, "h3_sla_attention"},
    {SHADER_GEMM_FP16_TC,  3, "gemm_fp16_tc"},
    {SHADER_GEMM_I8_TILED, 3, "gemm_i8_tiled"},
};

static int verify_shaders(wubumm_vk_ctx_t *vk) {
    int bad = 0;
    size_t n = sizeof(g_shader_expect) / sizeof(g_shader_expect[0]);
    for (size_t i = 0; i < n; i++) {
        uint32_t got = wubumm_vk_shader_buffers(vk, g_shader_expect[i].id);
        int ok = (got == (uint32_t)g_shader_expect[i].bufs);
        fprintf(stderr, "SHADER-ID %-20s id=%2d bufs=%u expect=%d %s\n",
                g_shader_expect[i].name, g_shader_expect[i].id, got,
                g_shader_expect[i].bufs, ok ? "OK" : "MISMATCH");
        if (!ok) bad++;
    }
    if (bad) {
        fprintf(stderr, "FATAL: %d shader id(s) do not match the registry; refusing to run a "
                        "block loop that would dispatch into the wrong kernel\n", bad);
        return -1;
    }
    return 0;
}

/* Box-Muller Gaussian PRNG moved to src/h3vk2_rng.c (gauss_seed_set / gauss_next /
 * gauss_rand_lcg) on 2026-11-29: the same 15-bit LCG was copy-pasted into three files. */

/* Load a tensor from safetensors as F32 */
/* load_st_f32 + load_st_i8 moved to src/h3vk2_wload.c (2026-11-29): both were byte-identical to
 * h3vk2_wload_f32 / h3vk2_wload_i8, so this file now calls the one implementation. */

/* load_st_f32_direct + load_st_bf16_f32 moved to src/h3vk2_wload.c (2026-11-29) so this file
 * and the v2 pipeline share one implementation instead of two. */

/*
 * Per-block weight structure.
 * INT8 weights are stored as raw uint8 (1 byte per element).
 * BF16/FP32 weights are converted to F32.
 *
 * Weight shapes (from checkpoint):
 *   qkv_proj:      [21504, 5376] = [3*IH, H]  -> split to Q/K/V each [IH, H]
 *   qkv_scale:     [21504, 1] = [3*IH, 1]     -> split to 3x [IH]
 *   out_proj:      [5376, 7168] = [H, IH]
 *   out_scale:     [5376, 1] = [H, 1]
 *   fc1:           [28672, 5376] = [2*FD, H]  -> split to gate/up each [FD, H]
 *   fc1_scale:     [28672, 1] = [2*FD, 1]     -> split to 2x [FD]
 *   fc2:           [5376, 14336] = [H, FD]
 *   fc2_scale:     [5376, 1] = [H, 1]
 */
typedef struct {
    uint8_t *qkv;       /* [3*IH * H] bytes */
    float *qkv_scale;   /* [3*IH] float32 */
    uint8_t *out;       /* [H * IH] bytes */
    float *out_scale;   /* [H] float32 */
    float *q_norm;      /* [HDIM] f32 */
    float *k_norm;      /* [HDIM] f32 */
    float *norm1;       /* [H] f32 */
    float *norm2;       /* [H] f32 */
    float *adaln_w;     /* [ADALN_SZ * TE] f32 */
    float *adaln_b;     /* [ADALN_SZ] f32 */
    uint8_t *fc1;       /* [2*FD * H] bytes (gate + up) */
    float *fc1_scale;   /* [2*FD] float32 */
    uint8_t *fc2;       /* [H * FD] bytes */
    float *fc2_scale;   /* [H] float32 */
} BlockWeights;

static void free_block_weights(BlockWeights *bw) {
    if (!bw) return;
    free(bw->qkv); free(bw->qkv_scale);
    free(bw->out); free(bw->out_scale);
    free(bw->q_norm); free(bw->k_norm);
    free(bw->norm1); free(bw->norm2);
    free(bw->adaln_w); free(bw->adaln_b);
    free(bw->fc1); free(bw->fc1_scale);
    free(bw->fc2); free(bw->fc2_scale);
    memset(bw, 0, sizeof(*bw));
}

static int load_block_weights(wubumm_st_t *st, int block_idx, BlockWeights *bw) {
    char name[256];
    size_t qkv_bytes = (size_t)3 * IH * H;   /* 346816512 */
    size_t out_bytes = (size_t)H * IH;        /* 38535168 */
    size_t fc1_bytes = (size_t)2 * FD * H;    /* 154140672 */
    size_t fc2_bytes = (size_t)H * FD;        /* 77070336 */

    memset(bw, 0, sizeof(*bw));

    /* QKV proj: INT8 [21504, 5376] + scale [21504, 1] */
    snprintf(name, 256, "blocks.%d.attn.qkv_proj.weight", block_idx);
    bw->qkv = (uint8_t*)malloc(qkv_bytes);
    if (h3vk2_wload_i8(st, name, bw->qkv, (int64_t)qkv_bytes) < 0) return -1;

    snprintf(name, 256, "blocks.%d.attn.qkv_proj.weight_scale", block_idx);
    bw->qkv_scale = (float*)malloc(3 * IH * sizeof(float));
    int64_t sc_cnt;
    float *sc_tmp = h3vk2_wload_f32(st, name, 3 * IH);
    if (!sc_tmp) return -1;
    memcpy(bw->qkv_scale, sc_tmp, 3 * IH * sizeof(float));
    free(sc_tmp);

    /* Output proj: INT8 [5376, 7168] + scale [5376, 1] */
    snprintf(name, 256, "blocks.%d.attn.out_proj.weight", block_idx);
    bw->out = (uint8_t*)malloc(out_bytes);
    if (h3vk2_wload_i8(st, name, bw->out, (int64_t)out_bytes) < 0) return -1;

    snprintf(name, 256, "blocks.%d.attn.out_proj.weight_scale", block_idx);
    bw->out_scale = (float*)malloc(H * sizeof(float));
    sc_tmp = h3vk2_wload_f32(st, name, H);
    if (!sc_tmp) return -1;
    memcpy(bw->out_scale, sc_tmp, H * sizeof(float));
    free(sc_tmp);

    /* QK norm: BF16 [128] -> F32 */
    snprintf(name, 256, "blocks.%d.attn.q_norm.weight", block_idx);
    bw->q_norm = (float*)malloc(HDIM * sizeof(float));
    if (h3vk2_wload_bf16_f32(st, name, bw->q_norm, HDIM) < 0) return -1;

    snprintf(name, 256, "blocks.%d.attn.k_norm.weight", block_idx);
    bw->k_norm = (float*)malloc(HDIM * sizeof(float));
    if (h3vk2_wload_bf16_f32(st, name, bw->k_norm, HDIM) < 0) return -1;

    /* norm1, norm2: BF16 [5376] -> F32 */
    snprintf(name, 256, "blocks.%d.norm1.weight", block_idx);
    bw->norm1 = (float*)malloc(H * sizeof(float));
    if (h3vk2_wload_bf16_f32(st, name, bw->norm1, H) < 0) return -1;

    snprintf(name, 256, "blocks.%d.norm2.weight", block_idx);
    bw->norm2 = (float*)malloc(H * sizeof(float));
    if (h3vk2_wload_bf16_f32(st, name, bw->norm2, H) < 0) return -1;

    /* AdaLN proj: FP32 [96768, 8] and bias [96768] */
    snprintf(name, 256, "blocks.%d.adaln_proj.linear.weight", block_idx);
    bw->adaln_w = (float*)malloc(ADALN_SZ * TE * sizeof(float));
    if (h3vk2_wload_f32_direct(st, name, bw->adaln_w, ADALN_SZ * TE) < 0) return -1;

    snprintf(name, 256, "blocks.%d.adaln_proj.linear.bias", block_idx);
    bw->adaln_b = (float*)malloc(ADALN_SZ * sizeof(float));
    if (h3vk2_wload_f32_direct(st, name, bw->adaln_b, ADALN_SZ) < 0) return -1;

    /* MLP fc1: INT8 [28672, 5376] + scale [28672, 1] */
    snprintf(name, 256, "blocks.%d.mlp.fc1.weight", block_idx);
    bw->fc1 = (uint8_t*)malloc(fc1_bytes);
    if (h3vk2_wload_i8(st, name, bw->fc1, (int64_t)fc1_bytes) < 0) return -1;

    snprintf(name, 256, "blocks.%d.mlp.fc1.weight_scale", block_idx);
    bw->fc1_scale = (float*)malloc(2 * FD * sizeof(float));
    sc_tmp = h3vk2_wload_f32(st, name, 2 * FD);
    if (!sc_tmp) return -1;
    memcpy(bw->fc1_scale, sc_tmp, 2 * FD * sizeof(float));
    free(sc_tmp);

    /* MLP fc2: INT8 [5376, 14336] + scale [5376, 1] */
    snprintf(name, 256, "blocks.%d.mlp.fc2.weight", block_idx);
    bw->fc2 = (uint8_t*)malloc(fc2_bytes);
    if (h3vk2_wload_i8(st, name, bw->fc2, (int64_t)fc2_bytes) < 0) return -1;

    snprintf(name, 256, "blocks.%d.mlp.fc2.weight_scale", block_idx);
    bw->fc2_scale = (float*)malloc(H * sizeof(float));
    sc_tmp = h3vk2_wload_f32(st, name, H);
    if (!sc_tmp) return -1;
    memcpy(bw->fc2_scale, sc_tmp, H * sizeof(float));
    free(sc_tmp);

    return 0;
}

int main(int argc, char **argv) {
    fprintf(stderr, "=== H3 DiT Safetensors Engine ===\n");
    fflush(stderr);

    if (argc < 3) {
        fprintf(stderr, "Usage: %s <safetensors_path> <num_steps>\n", argv[0]);
        return 1;
    }
    const char *st_path = argv[1];
    int num_steps = atoi(argv[2]);
    if (num_steps < 1) num_steps = 1;
    if (num_steps > 4) num_steps = 4;

    printf("Loading safetensors: %s\n", st_path);
    fflush(stdout);

    /* 1. Open safetensors file (mmap) */
    wubumm_st_t *st = wubumm_st_open(st_path);
    if (!st) { fprintf(stderr, "FAIL: cannot open %s\n", st_path); return 1; }

    /* 2. Create Vulkan context */
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "FAIL: no Vulkan\n"); wubumm_st_close(st); return 1; }
    fprintf(stderr, "VK device: %s\n", wubumm_vk_device_name(vk));
    fflush(stderr);
    if (verify_shaders(vk) != 0) { wubumm_st_close(st); return 1; }

    /* Load text embeddings BEFORE buffer allocation */
    int text_len = 1;
    float *text_emb_backup = NULL;
    const char *text_file = (argc > 4) ? argv[4] : NULL;
    
    if (text_file) {
        FILE *tf = fopen(text_file, "rb");
        if (tf) {
            int tdims[2];
            fread(tdims, sizeof(int), 2, tf);
            fprintf(stderr, "  Text embeddings: [%d, %d]\n", tdims[0], tdims[1]);
            text_len = tdims[0];
            text_emb_backup = (float*)malloc((size_t)text_len * tdims[1] * sizeof(float));
            fread(text_emb_backup, sizeof(float), (size_t)text_len * tdims[1], tf);
            fclose(tf);
        }
    }
    if (!text_emb_backup) {
        text_emb_backup = (float*)calloc((size_t)text_len * H, sizeof(float));
    }
    int total_tokens = NUM_PATCHES + text_len;
    fprintf(stderr, "  Total tokens: %d (video) + %d (text) = %d\n", NUM_PATCHES, text_len, total_tokens);
    fflush(stderr);

    /* Buffer sizes */
    size_t x_bytes = (size_t)total_tokens * H * sizeof(float);
    size_t qkv_bytes = (size_t)total_tokens * IH * sizeof(float);
    size_t ff_bytes = (size_t)total_tokens * FD * sizeof(float);
    size_t gate_bytes = H * sizeof(float);

    /* Weight sizes */
    size_t wq_bytes = (size_t)IH * H;      /* 38535168 */
    size_t wf_bytes = (size_t)FD * H;      /* 77070336 */
    size_t wq_full_bytes = (size_t)3 * IH * H;  /* for fused QKV */
    size_t wf_full_bytes = (size_t)2 * FD * H;  /* for fused fc1 */

    /* Activation buffers (device-local) */
    wubumm_vk_buf_t *gpu_x = wubumm_vk_buf_create(vk, x_bytes, 0);
    wubumm_vk_buf_t *gpu_q = wubumm_vk_buf_create(vk, qkv_bytes, 0);
    wubumm_vk_buf_t *gpu_k = wubumm_vk_buf_create(vk, qkv_bytes, 0);
    wubumm_vk_buf_t *gpu_v = wubumm_vk_buf_create(vk, qkv_bytes, 0);
    wubumm_vk_buf_t *gpu_attn = wubumm_vk_buf_create(vk, qkv_bytes, 0);
    wubumm_vk_buf_t *gpu_o = wubumm_vk_buf_create(vk, x_bytes, 0);
    wubumm_vk_buf_t *gpu_gate = wubumm_vk_buf_create(vk, ff_bytes, 0);
    wubumm_vk_buf_t *gpu_up = wubumm_vk_buf_create(vk, ff_bytes, 0);
    wubumm_vk_buf_t *gpu_ff = wubumm_vk_buf_create(vk, ff_bytes, 0);
    wubumm_vk_buf_t *gpu_temp = wubumm_vk_buf_create(vk, x_bytes, 0);
    wubumm_vk_buf_t *gpu_cos_sin = wubumm_vk_buf_create(vk, (size_t)total_tokens * 96 * sizeof(float), 0);

    /* SLA attention buffers */
    int sla_blk = 64;
    int sla_n_q_blocks = (total_tokens + sla_blk - 1) / sla_blk;
    int sla_n_k_blocks = (total_tokens + sla_blk - 1) / sla_blk;
    int sla_topk = (int)(0.15f * sla_n_k_blocks);  /* keep 15% of key blocks */
    if (sla_topk < 1) sla_topk = 1;
    wubumm_vk_buf_t *gpu_sla_lut = wubumm_vk_buf_create(vk, (size_t)sla_n_q_blocks * sla_topk * sizeof(int), 0);
    wubumm_vk_buf_t *gpu_sla_H = wubumm_vk_buf_create(vk, (size_t)HEADS * HDIM * HDIM * sizeof(float), 0);
    wubumm_vk_buf_t *gpu_sla_Z = wubumm_vk_buf_create(vk, (size_t)HEADS * HDIM * sizeof(float), 0);

    /* AdaLN 6-param buffers */
    wubumm_vk_buf_t *gpu_s_msa = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_sc_msa = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_g_msa = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_s_mlp = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_sc_mlp = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_g_mlp = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_temb = wubumm_vk_buf_create(vk, TE * sizeof(float), 0);

    /* Weight buffers: INT8 raw (1 byte per element) + scale (float32) */
    /* QKV: 3 separate [IH, H] each */
    wubumm_vk_buf_t *bq   = wubumm_vk_buf_create(vk, wq_bytes, 0);
    wubumm_vk_buf_t *bqs  = wubumm_vk_buf_create(vk, IH * 4, 0);
    wubumm_vk_buf_t *bk   = wubumm_vk_buf_create(vk, wq_bytes, 0);
    wubumm_vk_buf_t *bks  = wubumm_vk_buf_create(vk, IH * 4, 0);
    wubumm_vk_buf_t *bv   = wubumm_vk_buf_create(vk, wq_bytes, 0);
    wubumm_vk_buf_t *bvs  = wubumm_vk_buf_create(vk, IH * 4, 0);
    /* Out proj: [H, IH] */
    wubumm_vk_buf_t *bo   = wubumm_vk_buf_create(vk, wq_bytes, 0);
    wubumm_vk_buf_t *bos  = wubumm_vk_buf_create(vk, H * 4, 0);
    /* FFN gate/up: each [FD, H] */
    wubumm_vk_buf_t *bfg  = wubumm_vk_buf_create(vk, wf_bytes, 0);
    wubumm_vk_buf_t *bfgs = wubumm_vk_buf_create(vk, FD * 4, 0);
    wubumm_vk_buf_t *bf1  = wubumm_vk_buf_create(vk, wf_bytes, 0);
    wubumm_vk_buf_t *bf1s = wubumm_vk_buf_create(vk, FD * 4, 0);
    /* FFN down: [H, FD] */
    wubumm_vk_buf_t *bf2  = wubumm_vk_buf_create(vk, wf_bytes, 0);
    wubumm_vk_buf_t *bf2s = wubumm_vk_buf_create(vk, H * 4, 0);

    /* FP32 weight buffers */
    wubumm_vk_buf_t *gpu_patch_w = wubumm_vk_buf_create(vk, H * VIDEO_CH * 4, 0);
    wubumm_vk_buf_t *gpu_patch_b = wubumm_vk_buf_create(vk, H * 4, 0);

    if (!gpu_x || !gpu_q || !gpu_k || !gpu_v || !gpu_attn || !gpu_o) {
        fprintf(stderr, "FAIL: buffers\n"); return 1;
    }
    fprintf(stderr, "  GPU buffers created OK\n"); fflush(stderr);

    /* ===== Load global weights from safetensors ===== */

    /* video_patch_proj: FP32 [5376, 96], bias [5376] */
    float *patch_w = (float*)malloc(H * VIDEO_CH * sizeof(float));
    float *patch_b = (float*)malloc(H * sizeof(float));
    if (h3vk2_wload_f32_direct(st, "video_patch_proj.weight", patch_w, H * VIDEO_CH) < 0) {
        fprintf(stderr, "  WARNING: video_patch_proj not found, using zeros\n");
        memset(patch_w, 0, H * VIDEO_CH * sizeof(float));
        memset(patch_b, 0, H * sizeof(float));
    } else {
        h3vk2_wload_f32_direct(st, "video_patch_proj.bias", patch_b, H);
    }
    wubumm_vk_buf_upload(vk, gpu_patch_w, patch_w, H * VIDEO_CH * sizeof(float));
    wubumm_vk_buf_upload(vk, gpu_patch_b, patch_b, H * sizeof(float));
    free(patch_w);
    fprintf(stderr, "  video_patch_proj loaded OK\n"); fflush(stderr);

    /* final_layer: norm is BF16, video_out is FP32 */
    float *final_w = (float*)malloc(VIDEO_CH * H * sizeof(float));
    float *final_b = (float*)malloc(VIDEO_CH * sizeof(float));
    float *final_n = (float*)malloc(H * sizeof(float));
    int has_final = (h3vk2_wload_f32_direct(st, "final_layer.video_out.weight", final_w, VIDEO_CH * H) == 0);
    if (has_final) {
        h3vk2_wload_f32_direct(st, "final_layer.video_out.bias", final_b, VIDEO_CH);
        h3vk2_wload_bf16_f32(st, "final_layer.norm.weight", final_n, H);
    }
    wubumm_vk_buf_t *gpu_fn = NULL, *gpu_fw = NULL;
    if (has_final) {
        gpu_fn = wubumm_vk_buf_create(vk, H * 4, 0);
        gpu_fw = wubumm_vk_buf_create(vk, VIDEO_CH * H * 4, 0);
        wubumm_vk_buf_upload(vk, gpu_fn, final_n, H * 4);
        wubumm_vk_buf_upload(vk, gpu_fw, final_w, VIDEO_CH * H * 4);
        free(final_w); free(final_b); free(final_n);
        fprintf(stderr, "  final_layer loaded OK\n"); fflush(stderr);
    } else {
        free(final_w); free(final_b); free(final_n);
    }

    /* adaln_t_table: FP32 [1025, 8] */
    float *adaln_table = (float*)malloc(1025 * TE * sizeof(float));
    if (h3vk2_wload_f32_direct(st, "adaln_t_table", adaln_table, 1025 * TE) < 0) {
        fprintf(stderr, "  WARNING: adaln_t_table not found, computing sinusoidal\n");
        for (int i = 0; i < 1025; i++)
            for (int j = 0; j < TE; j++)
                adaln_table[i * TE + j] = sinf((float)i / 1024.0f * (j + 1) * 3.14159265f);
    }
    fprintf(stderr, "  adaln_t_table loaded OK\n"); fflush(stderr);

    /* rope.inv_freq: FP32 [16] */
    float rope_inv_freq[16];
    if (h3vk2_wload_f32_direct(st, "rope.inv_freq", rope_inv_freq, 16) < 0) {
        fprintf(stderr, "  WARNING: rope.inv_freq not found, computing\n");
        for (int i = 0; i < 16; i++)
            rope_inv_freq[i] = 1.0f / powf(10000.0f, (2.0f * i) / 96.0f);
    }
    fprintf(stderr, "  rope.inv_freq loaded OK\n"); fflush(stderr);

    /* ===== Initialize video latent with Gaussian noise ===== */
    size_t latent_elems = LATENT_C * LATENT_T * LATENT_H * LATENT_W;
    float *latent = (float*)malloc(latent_elems * sizeof(float));
    gauss_seed_set(42);
    for (size_t i = 0; i < latent_elems; i++)
        latent[i] = gauss_rand_lcg();  /* sigma[0]=1.0, no scaling */

    /* Patchify: [24,7,16,28] -> [784, 96] */
    float *patches = (float*)malloc((size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
    int pidx = 0;
    for (int t = 0; t < LATENT_T; t++) {
        for (int h = 0; h < LATENT_H; h += 2) {
            for (int w = 0; w < LATENT_W; w += 2) {
                int idx = 0;
                for (int c = 0; c < LATENT_C; c++)
                    for (int dh = 0; dh < 2; dh++)
                        for (int dw = 0; dw < 2; dw++)
                            patches[pidx * VIDEO_CH + idx++] = latent[((size_t)c * LATENT_T + t) * LATENT_H * LATENT_W + (h+dh) * LATENT_W + (w+dw)];
                pidx++;
            }
        }
    }
    free(latent);

    /* Upload patches and apply video_patch_proj */
    wubumm_vk_buf_t *gpu_patches = wubumm_vk_buf_create(vk, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float), 0);
    wubumm_vk_buf_upload(vk, gpu_patches, patches, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
    free(patches);

    /* gpu_x = patches @ patch_w^T (FP32 GEMM shader 20) */
    /* C[M,N] = A[M,K] * B[N,K]: M=NUM_PATCHES, N=H, K=VIDEO_CH */
    { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)H, (uint32_t)VIDEO_CH, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {gpu_patches, gpu_patch_w, gpu_x};
      wubumm_vk_dispatch(vk, SHADER_GEMM_SIMPLE, bufs, 3, p, 6, NUM_PATCHES, H, 1); }

    /* Add bias on CPU (only video tokens) */
    {
        float *cpu_x_buf = (float*)malloc(x_bytes);
        wubumm_vk_buf_download(vk, gpu_x, cpu_x_buf, x_bytes);
        for (int i = 0; i < NUM_PATCHES; i++)
            for (int j = 0; j < H; j++)
                cpu_x_buf[i * H + j] += patch_b[j];
        /* Upload text embeddings AFTER video tokens */
        /* Layout: [video_tokens (0..NUM_PATCHES) | text_tokens (NUM_PATCHES..total_tokens)] */
        for (int t = 0; t < text_len; t++)
            for (int j = 0; j < H; j++)
                cpu_x_buf[(NUM_PATCHES + t) * H + j] = text_emb_backup[t * H + j];
        wubumm_vk_buf_upload(vk, gpu_x, cpu_x_buf, x_bytes);
        free(cpu_x_buf);
    }
    free(patch_b);

    /* text_emb_backup NOT freed here — used for restoration after each step */


    fflush(stdout);

    /* Denoising schedule: flow_shift=12.0 */
    int timesteps_4[] = {1024, 996, 945, 819};
    int *t_ptr = timesteps_4; int t_count = 4;
    if (num_steps < t_count) t_count = num_steps;

    wubumm_vk_buf_t *gpu_attn_buf = wubumm_vk_buf_create(vk, qkv_bytes, 0);

    /* ===== Main denoising loop (RESTRUCTURED: outer=blocks, inner=steps) ===== */

    /* Precompute cos_sin for QK RoPE (position-only, not timestep-dependent) */
    {
        float *cos_sin = (float*)malloc((size_t)total_tokens * 96 * sizeof(float));
        for (int n = 0; n < total_tokens; n++) {
            float pos[3];
            if (n >= NUM_PATCHES) {
                /* Text token: no RoPE */
                pos[0] = 0.0f; pos[1] = 0.0f; pos[2] = 0.0f;
            } else {
                /* Video token */
                int vn = n;
                int t = vn / (8 * 14);
                int rem = vn % (8 * 14);
                int hp = rem / 14;
                int wp = rem % 14;
                pos[0] = 2.0f * (t + 0.5f) / 7.0f - 1.0f;
                pos[1] = 2.0f * (hp + 0.5f) / 8.0f - 1.0f;
                pos[2] = 2.0f * (wp + 0.5f) / 14.0f - 1.0f;
            }
            for (int ax = 0; ax < 3; ax++) {
                for (int f = 0; f < 16; f++) {
                    float angle = 2.0f * 3.14159265f * pos[ax] * rope_inv_freq[f];
                    cos_sin[n * 96 + ax * 32 + f] = cosf(angle);
                    cos_sin[n * 96 + ax * 32 + 16 + f] = sinf(angle);
                }
            }
        }
        wubumm_vk_buf_upload(vk, gpu_cos_sin, cos_sin, (size_t)total_tokens * 96 * sizeof(float));
        free(cos_sin);
    }

    /* ===== Outer loop: over blocks (50) ===== */
    LARGE_INTEGER freq;
    QueryPerformanceFrequency(&freq);

    for (int bl = 0; bl < LAYERS; bl++) {
        LARGE_INTEGER block_start;
        QueryPerformanceCounter(&block_start);
        fprintf(stderr, "  Block %d: loading weights...\n", bl); fflush(stderr);

        /* Load block weights from safetensors ONCE per block */
        BlockWeights bw;
        if (load_block_weights(st, bl, &bw) < 0) {
            /* A missing/short block used to `break` and the engine then wrote the un-run latent
             * out as if it were a result. A wrong video is worse than no video. */
            fprintf(stderr, "  FATAL: block %d failed to load; refusing to emit an output\n", bl);
            return 1;
        }

        /* Upload block weight buffers ONCE per block (INT8 weights + scales) */
        /* QKV: split into Q, K, V (each [IH, H] = [7168, 5376]) */
        wubumm_vk_buf_upload(vk, bq, bw.qkv, wq_bytes);             /* Q: first IH rows */
        wubumm_vk_buf_upload(vk, bk, bw.qkv + wq_bytes, wq_bytes);  /* K: second IH rows */
        wubumm_vk_buf_upload(vk, bv, bw.qkv + 2*wq_bytes, wq_bytes); /* V: third IH rows */
        /* QKV scale: split similarly (each scale is [IH, 1] = IH*4 bytes) */
        wubumm_vk_buf_upload(vk, bqs, bw.qkv_scale, IH*4);
        wubumm_vk_buf_upload(vk, bks, bw.qkv_scale + IH, IH*4);
        wubumm_vk_buf_upload(vk, bvs, bw.qkv_scale + 2*IH, IH*4);
        /* Out proj */
        wubumm_vk_buf_upload(vk, bo, bw.out, wq_bytes);
        wubumm_vk_buf_upload(vk, bos, bw.out_scale, H*4);
        /* FFN */
        wubumm_vk_buf_upload(vk, bfg, bw.fc1, wf_bytes);
        wubumm_vk_buf_upload(vk, bf1, bw.fc1 + wf_bytes, wf_bytes);
        wubumm_vk_buf_upload(vk, bfgs, bw.fc1_scale, FD*4);
        wubumm_vk_buf_upload(vk, bf1s, bw.fc1_scale + FD, FD*4);
        wubumm_vk_buf_upload(vk, bf2, bw.fc2, wf_bytes);
        wubumm_vk_buf_upload(vk, bf2s, bw.fc2_scale, H*4);

        fprintf(stderr, "  Block %d: weights uploaded (%d total uploads for this block)\\n", bl, 14);
        fflush(stderr);

        /* ===== Inner loop: over denoising steps (4) ===== */
        for (int step = 0; step < t_count; step++) {
            int t_idx = t_ptr[step];
            printf("  Block %d, Step %d/%d (t=%d)\\n", bl, step+1, t_count, t_idx);
            fflush(stdout);

            /* Time embedding from adaln_t_table */
            float emb[TE];
            int t_idx_clamped = t_idx < 0 ? 0 : (t_idx > 1024 ? 1024 : t_idx);
            for (int i = 0; i < TE; i++)
                emb[i] = adaln_table[t_idx_clamped * TE + i];
            /* SiLU activation */
            for (int i = 0; i < TE; i++)
                emb[i] = emb[i] / (1.0f + expf(-emb[i]));
            wubumm_vk_buf_upload(vk, gpu_temb, emb, TE * sizeof(float));

            /* Compute AdaLN params on CPU: params[i] = adaln_b[i] + sum_k adaln_w[i*TE+k]*emb[k] */
            float *params = (float*)malloc(ADALN_SZ * sizeof(float));
            if (!params) { fprintf(stderr, "FAIL: malloc params\\n"); exit(1); }
            for (int i = 0; i < ADALN_SZ; i++) {
                float sum = bw.adaln_b[i];
                for (int k = 0; k < TE; k++)
                    sum += bw.adaln_w[i * TE + k] * emb[k];
                params[i] = sum;
            }

            /* Upload AdaLN 6-param buffers (these change per step) */
            wubumm_vk_buf_upload(vk, gpu_s_msa, params + 0*H, gate_bytes);
            wubumm_vk_buf_upload(vk, gpu_sc_msa, params + 1*H, gate_bytes);
            wubumm_vk_buf_upload(vk, gpu_g_msa, params + 2*H, gate_bytes);
            wubumm_vk_buf_upload(vk, gpu_s_mlp, params + 3*H, gate_bytes);
            wubumm_vk_buf_upload(vk, gpu_sc_mlp, params + 4*H, gate_bytes);
            wubumm_vk_buf_upload(vk, gpu_g_mlp, params + 5*H, gate_bytes);
            free(params);

            /* === ATTENTION BRANCH === */
            /* 1. norm1 + AdaLN modulate: output = rmsnorm(x) * gamma + beta */
            { uint32_t p[] = {0, 0, 0, (uint32_t)total_tokens, H};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_sc_msa, gpu_s_msa};
              wubumm_vk_dispatch(vk, SHADER_ADALN_MOD, bufs, 3, p, 5, total_tokens, 1, 1); }

            /* 2. QKV projections (INT8 GEMM with scale, shader 27) */
            { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bq, bqs, gpu_q};
              wubumm_vk_dispatch(vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, total_tokens, IH, 1); }
            { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bk, bks, gpu_k};
              wubumm_vk_dispatch(vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, total_tokens, IH, 1); }
            { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bv, bvs, gpu_v};
              wubumm_vk_dispatch(vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, total_tokens, IH, 1); }

            /* 2b. QK norm + RoPE on GPU (shader 31 = v6, full 96-dim 3-axis) */
            {
                uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)HEADS, (uint32_t)HDIM, (uint32_t)IH};
                wubumm_vk_buf_t *bufs[] = {gpu_q, gpu_k, gpu_cos_sin};
                wubumm_vk_dispatch(vk, SHADER_QK_NORM_ROPE, bufs, 3, p, 4, total_tokens, HEADS, 1);
            }

            /* 3. Dense Attention (GPU shader 24 = v6 chunked) */
            {
                int N = total_tokens;
                int chunk_N = 200;
                int n_chunks = (N + chunk_N - 1) / chunk_N;

                for (int c = 0; c < n_chunks; c++) {
                    int start_q = c * chunk_N;
                    int end_q = start_q + chunk_N;
                    if (end_q > N) end_q = N;
                    uint32_t p[] = {(uint32_t)start_q, (uint32_t)end_q, (uint32_t)HEADS, (uint32_t)HDIM, (uint32_t)IH, (uint32_t)N};
                    wubumm_vk_buf_t *bufs[] = {gpu_q, gpu_k, gpu_v, gpu_attn_buf};
                    wubumm_vk_dispatch(vk, SHADER_H3_ATTN_V6, bufs, 4, p, 6, end_q - start_q, HEADS, 1);
                }
            }

            /* 4. Output projection (INT8 GEMM with scale) */
            { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)H, (uint32_t)IH, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_attn_buf, bo, bos, gpu_o};
              wubumm_vk_dispatch(vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, total_tokens, H, 1); }

            /* 5. Gated residual: temp = gate_msa * o, x += temp */
            { uint32_t p[] = {(uint32_t)(total_tokens * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_g_msa, gpu_o, gpu_temp};
              wubumm_vk_dispatch(vk, SHADER_ELEMWISE_MUL, bufs, 3, p, 4, (total_tokens*H+255)/256, 1, 1); }
            { uint32_t p[] = {(uint32_t)(total_tokens * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_temp, gpu_x};
              wubumm_vk_dispatch(vk, SHADER_ELEMWISE_ADD, bufs, 3, p, 4, (total_tokens*H+255)/256, 1, 1); }

            /* === MLP BRANCH === */
            /* 6. norm2 + AdaLN modulate */
            { uint32_t p[] = {0, 0, 0, (uint32_t)total_tokens, H};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_sc_mlp, gpu_s_mlp};
              wubumm_vk_dispatch(vk, SHADER_ADALN_MOD, bufs, 3, p, 5, total_tokens, 1, 1); }

            /* 7. FFN gate + up (INT8 GEMM with scale) */
            { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)FD, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bfg, bfgs, gpu_gate};
              wubumm_vk_dispatch(vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, total_tokens, FD, 1); }
            { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)FD, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bf1, bf1s, gpu_up};
              wubumm_vk_dispatch(vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, total_tokens, FD, 1); }

            /* 8. SwiGLU */
            { uint32_t p[] = {(uint32_t)(total_tokens * FD), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_gate, gpu_up, gpu_ff};
              wubumm_vk_dispatch(vk, SHADER_SWIGLU, bufs, 3, p, 4, (total_tokens*FD+255)/256, 1, 1); }

            /* 9. FFN down (INT8 GEMM with scale) */
            { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)H, (uint32_t)FD, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_ff, bf2, bf2s, gpu_o};
              wubumm_vk_dispatch(vk, SHADER_GEMM_I8_TILED, bufs, 4, p, 6, total_tokens, H, 1); }

            /* 10. Gated residual */
            { uint32_t p[] = {(uint32_t)(total_tokens * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_g_mlp, gpu_o, gpu_temp};
              wubumm_vk_dispatch(vk, SHADER_ELEMWISE_MUL, bufs, 3, p, 4, (total_tokens*H+255)/256, 1, 1); }
            { uint32_t p[] = {(uint32_t)(total_tokens * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_temp, gpu_x};
              wubumm_vk_dispatch(vk, SHADER_ELEMWISE_ADD, bufs, 3, p, 4, (total_tokens*H+255)/256, 1, 1); }

            /* Restore text embeddings after each step (they get corrupted by denoising) */
            if (text_len > 0) {
                float *cpu_x_restore = (float*)malloc(x_bytes);
                wubumm_vk_buf_download(vk, gpu_x, cpu_x_restore, x_bytes);
                for (int t = 0; t < text_len; t++)
                    for (int j = 0; j < H; j++)
                        cpu_x_restore[(NUM_PATCHES + t) * H + j] = text_emb_backup[t * H + j];
                wubumm_vk_buf_upload(vk, gpu_x, cpu_x_restore, x_bytes);
                free(cpu_x_restore);
            }
        } /* end inner step loop */

        free_block_weights(&bw);

        /* Reset command pool every 10 blocks to prevent command buffer exhaustion */
        if (bl % 10 == 9) {
            wubumm_vk_reset_pool_no_wait(vk);
        }

        LARGE_INTEGER block_end;
        QueryPerformanceCounter(&block_end);
        double block_ms = (double)(block_end.QuadPart - block_start.QuadPart) * 1000.0 / freq.QuadPart;
        printf("    Block %d done (%.0f ms for %d steps)\\n", bl, block_ms, t_count); fflush(stdout);
    } /* end outer block loop */


    /* ===== Final layer ===== */
    printf("  Final layer...\n");
    fflush(stdout);

    wubumm_vk_buf_t *gpu_fo = wubumm_vk_buf_create(vk, (size_t)NUM_PATCHES * VIDEO_CH * 4, 0);

    if (gpu_fw) {
        /* RMSNorm */
        { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)H, 0};
          wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_fn};
          wubumm_vk_dispatch(vk, SHADER_RMSNORM_V2, bufs, 2, p, 3, NUM_PATCHES, 1, 1); }

        /* GEMM: output = x @ W^T */
        { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)VIDEO_CH, (uint32_t)H, 0, 0, 0};
          wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_fw, gpu_fo};
          wubumm_vk_dispatch(vk, SHADER_GEMM_SIMPLE, bufs, 3, p, 6, NUM_PATCHES, VIDEO_CH, 1); }

        /* Bias on CPU */
        {
            float *cpu_fo = (float*)malloc((size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
            wubumm_vk_buf_download(vk, gpu_fo, cpu_fo, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
            float fb[VIDEO_CH];
            h3vk2_wload_f32_direct(st, "final_layer.video_out.bias", fb, VIDEO_CH);
            for (int i = 0; i < NUM_PATCHES; i++)
                for (int j = 0; j < VIDEO_CH; j++)
                    cpu_fo[i * VIDEO_CH + j] += fb[j];
            wubumm_vk_buf_upload(vk, gpu_fo, cpu_fo, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
            free(cpu_fo);
        }
    }

    /* Download result [NUM_PATCHES, VIDEO_CH] = [784, 96] */
    float *result = (float*)malloc((size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
    wubumm_vk_buf_download(vk, gpu_fo, result, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
    
    /* DEBUG: check DiT output BEFORE unpatchify */
    int dit_nz = 0, dit_nan = 0;
    for (int i = 0; i < NUM_PATCHES * VIDEO_CH; i++) {
        if (result[i] != 0.0f) dit_nz++;
        if (result[i] != result[i]) dit_nan++;
    }
    printf("  DiT raw output [784,96]: non-zero=%d/%d NaN=%d\n", dit_nz, NUM_PATCHES*VIDEO_CH, dit_nan);

    /* Convert to VAE input format: [3136, 24] token-major
     * DiT patch order: t-major, then h, then w (matching VAE token layout)
     * Each patch is [C*patch_h*patch_w] = [24*2*2] = [96] values
     * Rearrange to [token_idx, channel] layout */
    int seq = LATENT_T * LATENT_H * LATENT_W;  // 7*16*28 = 3136
    float *vae_input = (float*)malloc((size_t)seq * LATENT_C * sizeof(float));
    
    pidx = 0;
    for (int t = 0; t < LATENT_T; t++) {
        for (int h = 0; h < LATENT_H; h += 2) {
            for (int w = 0; w < LATENT_W; w += 2) {
                int token_idx = t * (LATENT_H * LATENT_W) + h * LATENT_W + w;
                // Patch contains 2x2 spatial values interleaved with channels
                // result[pidx*96 + c*4 + dh*2 + dw] = value for channel c, offset (dh,dw)
                // VAE expects [token_idx, c] = single value per channel per token
                // For 2x2 patches, we need to split into 4 separate tokens
                // Actually: VAE tokens are at FULL resolution, not patch resolution
                // The DiT output is at PATCH resolution (784 patches of 2x2)
                // We need to UNPATCHIFY to full resolution then lay out as tokens
                
                // Unpatchify: each patch -> 2x2 spatial locations
                for (int dh = 0; dh < 2; dh++) {
                    for (int dw = 0; dw < 2; dw++) {
                        int spatial_idx = (h + dh) * LATENT_W + (w + dw);
                        int full_token = t * (LATENT_H * LATENT_W) + spatial_idx;
                        for (int c = 0; c < LATENT_C; c++) {
                            // Within each patch: channel-major with spatial interleave
                            // result[pidx*96 + c*4 + dh*2 + dw]
                            vae_input[full_token * LATENT_C + c] = result[pidx * VIDEO_CH + c * 4 + dh * 2 + dw];
                        }
                    }
                }
                pidx++;
            }
        }
    }
    
    int nz = 0, nan_c = 0;
    for (size_t i = 0; i < (size_t)seq * LATENT_C; i++) {
        if (vae_input[i] != 0.0f) nz++;
        if (vae_input[i] != vae_input[i]) nan_c++;
    }
    printf("  Output: shape=[%d, %d] non-zero=%d/%d NaN=%d\n", seq, LATENT_C, nz, seq*LATENT_C, nan_c);

    /* Save output in VAE format: [3136, 24] with 8-byte header */
    const char *out_file = (argc > 3) ? argv[3] : "build/h3_dit_output_vae_format.bin";
    FILE *f = fopen(out_file, "wb");
    if (f) {
        int od[] = {seq, LATENT_C};
        fwrite(od, sizeof(int), 2, f);
        fwrite(vae_input, sizeof(float), (size_t)seq * LATENT_C, f);
        fclose(f);
        printf("  Saved: %s\n", out_file);
    }

    /* Cleanup */
    free(result); free(vae_input);
    free(adaln_table);
    free(text_emb_backup);
    wubumm_st_close(st);
    wubumm_vk_wait(vk);
    wubumm_vk2_destroy(vk);

    printf("DONE\n");
    return 0;
}
