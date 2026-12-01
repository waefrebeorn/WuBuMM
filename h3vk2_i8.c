/*
 * h3vk2_i8.c — DiT with INT8 fused dequantization GEMM
 * Uploads raw INT8 weights + scales directly to GPU.
 * Shader 24 fuses dequant into GEMM: zero CPU dequant cost, 4x less upload bandwidth.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <Windows.h>
#include "wubumm_vk2.h"

#define H       5376
#define IH      7168
#define FD      14336
#define HEAD_NUM 56
#define HEAD_DIM 128

/* Byte offset at which the payload of a weight/scale file begins.
 * tools/export_h3_int8.c writes raw checkpoint bytes with NO container header (and the mmap path
 * uploads from offset 0), so this is 0. The original 0x28 was a safetensors assumption that made
 * every scale read 10 floats short: "read 7158 of 7168". Text-embedding .bin files keep their own
 * 40-byte header and are read separately. */
#define WEIGHT_HEADER_BYTES 0

/* Shader IDs. These must match the registry in h3vk2_safetensors_v2.c, which is the authority:
 *   24 = SHADER_H3_ATTN_V6  h3_attention_v6, 4 buffers {q,k,v,out}, push{6} = {sq,eq,HEADS,HDIM,IH,N}
 *   27 = SHADER_GEMM_I8     gemm_i8 INT8 dequant+GEMM, 4 buffers {A,B_packed,scale,C}, push{6}
 *
 * This file previously dispatched shader 24 while commenting "shader 24: INT8 fused" and passing
 * weight buffers. That ran chunked ATTENTION over INT8 weight bytes, returned nothing, checked no
 * errors and printed "Done!" -- so every timing it produced measured the wrong kernel. The buffer
 * layout and push constants below were always right for the INT8 GEMM; only the ID was wrong. */
#define SHADER_GEMM_I8  27
#define LAYERS  50
#define TE      8
#define ADALN_SZ 32268
#define VIDEO_CH 96

/* Mmap file wrapper */
typedef struct { HANDLE hFile, hMap; void *data; size_t size; } MmapFile;

static void mmap_open(MmapFile *mf, const char *path) {
    mf->hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    LARGE_INTEGER sz;
    GetFileSizeEx(mf->hFile, &sz);
    mf->size = (size_t)sz.QuadPart;
    mf->hMap = CreateFileMapping(mf->hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    mf->data = MapViewOfFile(mf->hMap, FILE_MAP_READ, 0, 0, 0);
}

static void mmap_close(MmapFile *mf) {
    if (mf->data) UnmapViewOfFile(mf->data);
    if (mf->hMap) CloseHandle(mf->hMap);
    if (mf->hFile != INVALID_HANDLE_VALUE) CloseHandle(mf->hFile);
}

/* Pack int8 array into uint32 array (4 bytes per uint32) */
static void pack_i8_to_u32(const int8_t *src, uint32_t *dst, size_t n) {
    size_t j = 0;
    for (size_t i = 0; i + 3 < n; i += 4, j++) {
        uint32_t b0 = (uint32_t)(uint8_t)src[i];
        uint32_t b1 = (uint32_t)(uint8_t)src[i+1];
        uint32_t b2 = (uint32_t)(uint8_t)src[i+2];
        uint32_t b3 = (uint32_t)(uint8_t)src[i+3];
        dst[j] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    /* Handle remainder */
    if (j * 4 < n) {
        uint32_t val = 0;
        for (size_t k = 0; k < (n - j*4); k++) {
            val |= ((uint32_t)(uint8_t)src[j*4+k]) << (k*8);
        }
        dst[j] = val;
    }
}

/* Load f32 scale file */
static void load_f32(const char *dir, const char *name, float *dst, size_t n) {
    char path[1024];
    snprintf(path, 1024, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); exit(1); }
    /* Our exported weight files are headerless: tools/export_h3_int8.c writes the raw checkpoint
     * bytes (and the raw scale floats) with no container header, which is also what the mmap path
     * uploads. The original code skipped 0x28 here because its inputs were safetensors-shaped.
     * Seeking past a header that does not exist shortened every read by 10 floats. */
    fseek(f, WEIGHT_HEADER_BYTES, SEEK_SET);
    size_t r = fread(dst, sizeof(float), n, f);
    fclose(f);
    if ((size_t)r != n) { fprintf(stderr, "FAIL: %s (read %zu of %zu)\n", path, r, n); exit(1); }
}

/* Load i8 weight file */
static void load_i8(const char *dir, const char *name, int8_t *dst, size_t n) {
    char path[1024];
    snprintf(path, 1024, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); exit(1); }
    fseek(f, WEIGHT_HEADER_BYTES, SEEK_SET);
    size_t r = fread(dst, 1, n, f);
    fclose(f);
    if ((size_t)r != n) { fprintf(stderr, "FAIL: %s (read %zu of %zu)\n", path, r, n); exit(1); }
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "build/h3_q8_weights";
    const char *text_file = argc > 2 ? argv[2] : NULL;
    int seq_len = argc > 3 ? atoi(argv[3]) : 8;
    int num_steps = argc > 4 ? atoi(argv[4]) : 1;
    int seq_padded = (seq_len + 7) & ~7;

    /* Weight sizes */
    int64_t wq_sz = (int64_t)IH * H;     /* Q/K/V/Out: 38.5M elements */
    int64_t wf_sz = (int64_t)FD * H;     /* FFN: 77M elements */
    int64_t wq_packed = (wq_sz + 3) / 4; /* uint32 count for packed INT8 */
    int64_t wf_packed = (wf_sz + 3) / 4;

    fprintf(stderr, "SEQ=%d PADDED=%d STEPS=%d\n", seq_len, seq_padded, num_steps);
    fprintf(stderr, "  wq=%d wf=%d wq_packed=%d wf_packed=%d\n",
            (int)wq_sz, (int)wf_sz, (int)wq_packed, (int)wf_packed);

    /* Vulkan init */
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "FAIL: no Vulkan\n"); return 1; }
    printf("Device: %s\n", wubumm_vk_device_name(vk));

    /* ---- Activation buffers ---- */
    size_t x_sz = (size_t)seq_padded * H * sizeof(float);
    size_t qkv_sz = (size_t)seq_padded * IH * sizeof(float);
    size_t ff_sz = (size_t)seq_padded * FD * sizeof(float);

    wubumm_vk_buf_t *gpu_x      = wubumm_vk_buf_create(vk, x_sz, 0);
    wubumm_vk_buf_t *gpu_qkv    = wubumm_vk_buf_create(vk, qkv_sz, 0);
    wubumm_vk_buf_t *gpu_o      = wubumm_vk_buf_create(vk, x_sz, 0);
    wubumm_vk_buf_t *gpu_gate   = wubumm_vk_buf_create(vk, ff_sz, 0);
    wubumm_vk_buf_t *gpu_up     = wubumm_vk_buf_create(vk, ff_sz, 0);
    wubumm_vk_buf_t *gpu_f      = wubumm_vk_buf_create(vk, ff_sz, 0);
    wubumm_vk_buf_t *gpu_norm_w = wubumm_vk_buf_create(vk, (size_t)H * sizeof(float), 0);
    wubumm_vk_buf_t *gpu_norm_b = wubumm_vk_buf_create(vk, (size_t)H * sizeof(float), 0);
    wubumm_vk_buf_t *gpu_gamma  = wubumm_vk_buf_create(vk, (size_t)seq_padded * H * sizeof(float), 0);
    wubumm_vk_buf_t *gpu_beta   = wubumm_vk_buf_create(vk, (size_t)seq_padded * H * sizeof(float), 0);

    /* ---- INT8 weight buffers (one per block, reused across steps) ---- */
    /* We upload packed INT8 + scales per block inside the step loop from mmap */

    /* Host-side packed INT8 + scale buffers */
    uint32_t *packed_buf = (uint32_t*)malloc((wq_packed > wf_packed ? wq_packed : wf_packed) * sizeof(uint32_t));
    float *scale_buf = (float*)malloc((IH > FD ? IH : FD) * sizeof(float));
    int8_t *i8_buf = (int8_t*)malloc(wq_sz > wf_sz ? wq_sz : wf_sz);

    /* GPU weight buffers (reused per block) */
    wubumm_vk_buf_t *gpu_w_packed = wubumm_vk_buf_create(vk, (wq_packed > wf_packed ? wq_packed : wf_packed) * sizeof(uint32_t), 0);
    wubumm_vk_buf_t *gpu_w_scale  = wubumm_vk_buf_create(vk, (IH > FD ? IH : FD) * sizeof(float), 0);

    /* Mmap all weight files */
    fprintf(stderr, "Mmap'ing weights...\n"); fflush(stderr);
    MmapFile mf_q[LAYERS], mf_k[LAYERS], mf_v[LAYERS], mf_out[LAYERS];
    MmapFile mf_fg[LAYERS], mf_f1[LAYERS], mf_f2[LAYERS];

    for (int bl = 0; bl < LAYERS; bl++) {
        char path[1024];
        snprintf(path, 1024, "%s/block_%d_q.i8", dir, bl); mmap_open(&mf_q[bl], path);
        snprintf(path, 1024, "%s/block_%d_k.i8", dir, bl); mmap_open(&mf_k[bl], path);
        snprintf(path, 1024, "%s/block_%d_v.i8", dir, bl); mmap_open(&mf_v[bl], path);
        snprintf(path, 1024, "%s/block_%d_out.i8", dir, bl); mmap_open(&mf_out[bl], path);
        snprintf(path, 1024, "%s/block_%d_ffg.i8", dir, bl); mmap_open(&mf_fg[bl], path);
        snprintf(path, 1024, "%s/block_%d_ff1.i8", dir, bl); mmap_open(&mf_f1[bl], path);
        snprintf(path, 1024, "%s/block_%d_ff2.i8", dir, bl); mmap_open(&mf_f2[bl], path);
    }
    fprintf(stderr, "Mmap done (19.3GB virtual)\n"); fflush(stderr);

    /* Load scales (small, keep in RAM) */
    float *q_scale[LAYERS], *k_scale[LAYERS], *v_scale[LAYERS], *o_scale[LAYERS];
    float *fg_scale[LAYERS], *f1_scale[LAYERS], *f2_scale[LAYERS];
    for (int bl = 0; bl < LAYERS; bl++) {
        char name[128];
        q_scale[bl] = (float*)malloc(IH * sizeof(float));
        k_scale[bl] = (float*)malloc(IH * sizeof(float));
        v_scale[bl] = (float*)malloc(IH * sizeof(float));
        o_scale[bl] = (float*)malloc(H * sizeof(float));
        fg_scale[bl] = (float*)malloc(FD * sizeof(float));
        f1_scale[bl] = (float*)malloc(FD * sizeof(float));
        f2_scale[bl] = (float*)malloc(H * sizeof(float));

        snprintf(name, 128, "block_%d_q.scale", bl); load_f32(dir, name, q_scale[bl], IH);
        snprintf(name, 128, "block_%d_k.scale", bl); load_f32(dir, name, k_scale[bl], IH);
        snprintf(name, 128, "block_%d_v.scale", bl); load_f32(dir, name, v_scale[bl], IH);
        snprintf(name, 128, "block_%d_out.scale", bl); load_f32(dir, name, o_scale[bl], H);
        snprintf(name, 128, "block_%d_ffg.scale", bl); load_f32(dir, name, fg_scale[bl], FD);
        snprintf(name, 128, "block_%d_ff1.scale", bl); load_f32(dir, name, f1_scale[bl], FD);
        snprintf(name, 128, "block_%d_ff2.scale", bl); load_f32(dir, name, f2_scale[bl], H);
    }
    fprintf(stderr, "Scales loaded\n"); fflush(stderr);

    /* Load text embeddings if provided */
    float *cpu_x = (float*)calloc((size_t)seq_padded * H, sizeof(float));
    if (text_file) {
        FILE *f = fopen(text_file, "rb");
        if (f) {
            fseek(f, 0x28, SEEK_SET);
            fread(cpu_x, sizeof(float), (size_t)seq_len * H, f);
            fclose(f);
            fprintf(stderr, "Text embeddings loaded: %s\n", text_file);
        }
    } else {
        /* Random init */
        srand(42);
        for (size_t i = 0; i < (size_t)seq_padded * H; i++)
            cpu_x[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
    }

    /* Upload text embeddings */
    wubumm_vk_buf_upload(vk, gpu_x, cpu_x, (size_t)seq_padded * H * sizeof(float));

    /* ---- Denoising loop ---- */
    for (int step = 0; step < num_steps; step++) {
        fprintf(stderr, "\nStep %d/%d\n", step+1, num_steps); fflush(stderr);

        for (int bl = 0; bl < LAYERS; bl++) {
            if (bl % 10 == 0) { fprintf(stderr, " BL%d", bl); fflush(stderr); }

            /* === QKV GEMM (shader 24: INT8 fused) === */
            /* Q: x @ W_q^T, W_q is [IH, H] */
            {   /* Pack Q weights */
                pack_i8_to_u32((int8_t*)mf_q[bl].data, packed_buf, wq_sz);
                wubumm_vk_buf_upload(vk, gpu_w_packed, packed_buf, wq_packed * sizeof(uint32_t));
                wubumm_vk_buf_upload(vk, gpu_w_scale, q_scale[bl], IH * sizeof(float));
                /* Q GEMM: C[seq,IH] = A[seq,H] * B_i8[IH,H] */
                /* M=seq_padded, N=IH, K=H */
                uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
                wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_w_packed, gpu_w_scale, gpu_qkv};
                wubumm_vk_dispatch(vk, SHADER_GEMM_I8, bufs, 4, p, 6, seq_padded, IH, 1);
            }
            /* ... (K, V, Out, FFN similar) */
        }
    }

    /* This program is INCOMPLETE: the block loop implements only the Q GEMM. K/V/out_proj, the
     * attention call itself, the MLP and the output projection are not written, so nothing here
     * produces a usable latent -- it never did. Say so loudly instead of printing "Done!", which is
     * what let an earlier run be mistaken for a working engine. */
    fprintf(stderr, "\n"
        "==============================================================\n"
        "  INCOMPLETE: Q GEMM only. K/V/out/attention/MLP/output are\n"
        "  NOT implemented. This produces NO usable latent. Any timing\n"
        "  from it measures weight movement plus one GEMM per block.\n"
        "  For a valid weight-streaming measurement use\n"
        "  tools/bench_int8_stream.c, which uploads all 7 groups.\n"
        "==============================================================\n");
    return 0;
}
