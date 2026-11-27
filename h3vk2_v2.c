/*
 * h3vk2_v2.c — H3 DiT GPU Pipeline v2: Full GPU-resident with AdaLN
 * Revolver/Hive pattern: all compute on GPU, intermediate results in GPU memory
 *
 * Build: cl /O2 /std:c11 /Isrc /IC:\VulkanSDK\1.4.357.0\Include /Fe:build\h3vk2_v2.exe h3vk2_v2.c /link C:\VulkanSDK\1.4.357.0\Lib\vulkan-1.lib
 * Usage: h3vk2_v2.exe <weights_dir> <text_embeddings_file> <seq_len> <num_steps>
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
#define HEADS   56
#define HD      128
#define LAYERS  50
#define TE      8
#define VIDEO_CH 96
#define ADALN_SZ 32268  /* 6 * 5376 = video AdaLN params */

static void load_f32(const char *dir, const char *name, float *dst, size_t n) {
    char path[1024]; snprintf(path, 1024, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); exit(1); }
    fread(dst, sizeof(float), n, f);
    fclose(f);
}

static void load_i8(const char *dir, const char *name, int8_t *dst, size_t n) {
    char path[1024]; snprintf(path, 1024, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); exit(1); }
    fread(dst, 1, n, f);
    fclose(f);
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "build/h3_q8_weights";
    const char *text_file = argc > 2 ? argv[2] : NULL;
    int seq_len = argc > 3 ? atoi(argv[3]) : 8;
    int num_steps = argc > 4 ? atoi(argv[4]) : 4;
    int seq_padded = (seq_len + 7) & ~7;

    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "FAIL: no Vulkan\n"); return 1; }
    printf("Device: %s, SEQ: %d (padded %d), Steps: %d\n",
           wubumm_vk_device_name(vk), seq_len, seq_padded, num_steps);
    fflush(stdout);

    /* ---- Sizes ---- */
    size_t x_sz = (size_t)seq_padded * H * sizeof(float);
    size_t qkv_sz = (size_t)seq_padded * IH * sizeof(float);
    size_t ff_sz = (size_t)seq_padded * FD * sizeof(float);

    /* ---- Weight sizes ---- */
    int64_t wq_sz = (int64_t)IH * H;
    int64_t wf_sz = (int64_t)FD * H;

    fprintf(stderr, "  x_sz=%.1fMB qkv_sz=%.1fMB ff_sz=%.1fMB wq=%.1fMB wf=%.1fMB\n",
            x_sz/1e6, qkv_sz/1e6, ff_sz/1e6, wq_sz*4/1e6, wf_sz*4/1e6); fflush(stderr);

    /* ---- Arena ---- */
    wubumm_vk_buf_t *gpu_x     = wubumm_vk_buf_create(vk, x_sz, 0);
    wubumm_vk_buf_t *gpu_q     = wubumm_vk_buf_create(vk, qkv_sz, 0);
    wubumm_vk_buf_t *gpu_k     = wubumm_vk_buf_create(vk, qkv_sz, 0);
    wubumm_vk_buf_t *gpu_v     = wubumm_vk_buf_create(vk, qkv_sz, 0);
    wubumm_vk_buf_t *gpu_a     = wubumm_vk_buf_create(vk, qkv_sz, 0);
    wubumm_vk_buf_t *gpu_o     = wubumm_vk_buf_create(vk, x_sz, 0);
    wubumm_vk_buf_t *gpu_gate  = wubumm_vk_buf_create(vk, ff_sz, 0);
    wubumm_vk_buf_t *gpu_up    = wubumm_vk_buf_create(vk, ff_sz, 0);
    wubumm_vk_buf_t *gpu_f     = wubumm_vk_buf_create(vk, ff_sz, 0);
    wubumm_vk_buf_t *gpu_ff_res = wubumm_vk_buf_create(vk, x_sz, 0);
    fprintf(stderr, "  activation buffers OK\n"); fflush(stderr);

    /* ---- Weight buffers (reused per block) ---- */
    /* INT8 packed: 4 bytes per element -> uint32 buffer */
    int64_t wq_packed = (wq_sz + 3) / 4;
    int64_t wf_packed = (wf_sz + 3) / 4;
    #define ALLOC(name, sz) wubumm_vk_buf_t *name = wubumm_vk_buf_create(vk, sz, 0); \
        if (!name) { fprintf(stderr, "FAIL: %s alloc\n", #name); return 1; }
    ALLOC(bq, wq_packed * sizeof(uint32_t))
    ALLOC(bk, wq_packed * sizeof(uint32_t))
    ALLOC(bv, wq_packed * sizeof(uint32_t))
    ALLOC(bo, wq_packed * sizeof(uint32_t))
    ALLOC(bfg, wf_packed * sizeof(uint32_t))
    ALLOC(bf1, wf_packed * sizeof(uint32_t))
    ALLOC(bf2, wf_packed * sizeof(uint32_t))
    /* Scale buffers */
    ALLOC(bqs, IH * sizeof(float))
    ALLOC(bks, IH * sizeof(float))
    ALLOC(bvs, IH * sizeof(float))
    ALLOC(bos, H * sizeof(float))
    ALLOC(bfgs, FD * sizeof(float))
    ALLOC(bf1s, FD * sizeof(float))
    ALLOC(bf2s, H * sizeof(float))
    fprintf(stderr, "  weight buffers OK\n"); fflush(stderr);

    /* ---- AdaLN buffers ---- */
    ALLOC(gpu_temb, TE * sizeof(float))
    ALLOC(gpu_adaln_w, ADALN_SZ * TE * sizeof(float))
    ALLOC(gpu_adaln_b, ADALN_SZ * sizeof(float))
    ALLOC(gpu_adaln_params, ADALN_SZ * sizeof(float))
    ALLOC(gpu_gamma_msa, H * sizeof(float))
    ALLOC(gpu_beta_msa, H * sizeof(float))
    ALLOC(gpu_gamma_mlp, H * sizeof(float))
    ALLOC(gpu_beta_mlp, H * sizeof(float))
    fprintf(stderr, "  AdaLN buffers OK\n"); fflush(stderr);
    #undef ALLOC

    /* ---- Mmap all weight files for zero-copy access ---- */
    fprintf(stderr, "  Mmap'ing weight files...\n"); fflush(stderr);
    typedef struct { HANDLE hFile, hMap; void *data; size_t size; } MmapFile;
    #define MMAP_OPEN(path, mf) do { \
        (mf).hFile = CreateFileA((path), GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL); \
        LARGE_INTEGER _sz; GetFileSizeEx((mf).hFile, &_sz); (mf).size = (size_t)_sz.QuadPart; \
        (mf).hMap = CreateFileMapping((mf).hFile, NULL, PAGE_READONLY, 0, 0, NULL); \
        (mf).data = MapViewOfFile((mf).hMap, FILE_MAP_READ, 0, 0, 0); \
    } while(0)
    
    MmapFile mf_q[LAYERS], mf_k[LAYERS], mf_v[LAYERS], mf_out[LAYERS];
    MmapFile mf_fg[LAYERS], mf_f1[LAYERS], mf_f2[LAYERS];
    MmapFile mf_qs[LAYERS], mf_ks[LAYERS], mf_vs[LAYERS], mf_os[LAYERS];
    MmapFile mf_fgs[LAYERS], mf_f1s[LAYERS], mf_f2s[LAYERS];
    
    for (int bl = 0; bl < LAYERS; bl++) {
        char path[1024];
        snprintf(path, 1024, "%s/block_%d_q.i8", dir, bl); MMAP_OPEN(path, mf_q[bl]);
        snprintf(path, 1024, "%s/block_%d_k.i8", dir, bl); MMAP_OPEN(path, mf_k[bl]);
        snprintf(path, 1024, "%s/block_%d_v.i8", dir, bl); MMAP_OPEN(path, mf_v[bl]);
        snprintf(path, 1024, "%s/block_%d_out.i8", dir, bl); MMAP_OPEN(path, mf_out[bl]);
        snprintf(path, 1024, "%s/block_%d_ffg.i8", dir, bl); MMAP_OPEN(path, mf_fg[bl]);
        snprintf(path, 1024, "%s/block_%d_ff1.i8", dir, bl); MMAP_OPEN(path, mf_f1[bl]);
        snprintf(path, 1024, "%s/block_%d_ff2.i8", dir, bl); MMAP_OPEN(path, mf_f2[bl]);
        snprintf(path, 1024, "%s/block_%d_q.scale", dir, bl); MMAP_OPEN(path, mf_qs[bl]);
        snprintf(path, 1024, "%s/block_%d_k.scale", dir, bl); MMAP_OPEN(path, mf_ks[bl]);
        snprintf(path, 1024, "%s/block_%d_v.scale", dir, bl); MMAP_OPEN(path, mf_vs[bl]);
        snprintf(path, 1024, "%s/block_%d_out.scale", dir, bl); MMAP_OPEN(path, mf_os[bl]);
        snprintf(path, 1024, "%s/block_%d_ffg.scale", dir, bl); MMAP_OPEN(path, mf_fgs[bl]);
        snprintf(path, 1024, "%s/block_%d_ff1.scale", dir, bl); MMAP_OPEN(path, mf_f1s[bl]);
        snprintf(path, 1024, "%s/block_%d_ff2.scale", dir, bl); MMAP_OPEN(path, mf_f2s[bl]);
        if (bl % 10 == 0) { fprintf(stderr, " %d", bl); fflush(stderr); }
    }
    fprintf(stderr, " done\n"); fflush(stderr);

    /* ---- Text embeddings ---- */
    int text_tokens = 0;
    float *cpu_x = (float*)calloc(x_sz, 1);
    if (text_file) {
        FILE *ef = fopen(text_file, "rb");
        if (ef) {
            int emb_seq, emb_dim;
            fread(&emb_seq, 4, 1, ef);
            fread(&emb_dim, 4, 1, ef);
            text_tokens = emb_seq;
            fread(cpu_x, sizeof(float), emb_seq * emb_dim, ef);
            fclose(ef);
        }
    }
    /* Initialize remaining rows with noise */
    srand(42);
    for (int i = (size_t)text_tokens * H; i < (size_t)seq_padded * H; i++)
        cpu_x[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f * 14.6f;
    wubumm_vk_buf_upload(vk, gpu_x, cpu_x, x_sz);

    /* ---- Load AdaLN t_table ---- */
    float *adaln_table = (float*)malloc(1025 * TE * sizeof(float));
    load_f32("build/h3_adaln_weights", "adaln_t_table.f32", adaln_table, 1025 * TE);

    /* ---- Denoising loop ---- */
    fprintf(stderr, "Starting denoising loop...\n"); fflush(stderr);
    for (int step = 0; step < num_steps; step++) {
        printf("Step %d/%d\n", step+1, num_steps);
        fprintf(stderr, "  Step %d: computing timestep embedding...\n", step); fflush(stderr);

        /* Compute timestep embedding */
        float t = (float)step / (num_steps > 1 ? num_steps - 1 : 1);
        int t_idx = (int)(t * 1024);
        if (t_idx > 1024) t_idx = 1024;
        float sigma = 14.6f * (1.0f - t);
        fprintf(stderr, "    t_idx=%d sigma=%.2f\n", t_idx, sigma); fflush(stderr);

        /* Copy timestep embedding to GPU */
        float emb[TE];
        memcpy(emb, adaln_table + t_idx * TE, TE * sizeof(float));
        wubumm_vk_buf_upload(vk, gpu_temb, emb, TE * sizeof(float));

        for (int bl = 0; bl < LAYERS; bl++) {
            /* Load AdaLN weights for this block */
            char wname[128];
            static float *adaln_scratch = NULL;
            if (!adaln_scratch) adaln_scratch = (float*)malloc(ADALN_SZ * TE * sizeof(float));
            snprintf(wname, 128, "block_%d_adaln_video_w.f32", bl);
            load_f32("build/h3_adaln_weights", wname, adaln_scratch, ADALN_SZ * TE);
            snprintf(wname, 128, "block_%d_adaln_video_b.f32", bl);
            float *adaln_b = (float*)malloc(ADALN_SZ * sizeof(float));
            load_f32("build/h3_adaln_weights", wname, adaln_b, ADALN_SZ);

            /* Compute AdaLN params on CPU: params = temb @ W^T + b
             * This avoids uploading 630MB weight matrix — just upload 126KB result */
            {
                float *params = (float*)malloc(ADALN_SZ * sizeof(float));
                for (int i = 0; i < ADALN_SZ; i++) {
                    float sum = adaln_b[i];
                    float *w_row = adaln_scratch + (size_t)i * TE;
                    for (int k = 0; k < TE; k++)
                        sum += emb[k] * w_row[k];
                    params[i] = sum;
                }
                wubumm_vk_buf_upload(vk, gpu_adaln_params, params, ADALN_SZ * sizeof(float));
                free(params);
            }
            free(adaln_b);

            /* Upload INT8 weights + scales (zero CPU dequant) */
            wubumm_vk_buf_upload(vk, bq, mf_q[bl].data, wq_packed * sizeof(uint32_t));
            wubumm_vk_buf_upload(vk, bqs, mf_qs[bl].data, IH * sizeof(float));
            wubumm_vk_buf_upload(vk, bk, mf_k[bl].data, wq_packed * sizeof(uint32_t));
            wubumm_vk_buf_upload(vk, bks, mf_ks[bl].data, IH * sizeof(float));
            wubumm_vk_buf_upload(vk, bv, mf_v[bl].data, wq_packed * sizeof(uint32_t));
            wubumm_vk_buf_upload(vk, bvs, mf_vs[bl].data, IH * sizeof(float));
            wubumm_vk_buf_upload(vk, bo, mf_out[bl].data, wq_packed * sizeof(uint32_t));
            wubumm_vk_buf_upload(vk, bos, mf_os[bl].data, H * sizeof(float));
            wubumm_vk_buf_upload(vk, bfg, mf_fg[bl].data, wf_packed * sizeof(uint32_t));
            wubumm_vk_buf_upload(vk, bfgs, mf_fgs[bl].data, FD * sizeof(float));
            wubumm_vk_buf_upload(vk, bf1, mf_f1[bl].data, wf_packed * sizeof(uint32_t));
            wubumm_vk_buf_upload(vk, bf1s, mf_f1s[bl].data, FD * sizeof(float));
            wubumm_vk_buf_upload(vk, bf2, mf_f2[bl].data, wf_packed * sizeof(uint32_t));
            wubumm_vk_buf_upload(vk, bf2s, mf_f2s[bl].data, H * sizeof(float));

            /* AdaLN params already computed on CPU and uploaded to gpu_adaln_params */

            /* Prepare gamma/beta for MSA branch (mode=0) using shader 19 */
            { uint32_t p[] = {0, 0, 0, 0, H};
              wubumm_vk_buf_t *bufs[] = {gpu_adaln_params, gpu_gamma_msa, gpu_beta_msa};
              wubumm_vk_dispatch(vk, 19, bufs, 3, p, 5, (H+255)/256, 1, 1); }

            /* Apply AdaLN modulation (shader 17): x = RMSNorm(x) * gamma + beta */
            { uint32_t p[] = {0, 0, 0, (uint32_t)seq_padded, H};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_gamma_msa, gpu_beta_msa};
              wubumm_vk_dispatch(vk, 17, bufs, 3, p, 5, seq_padded, 1, 1); }

            /* QKV GEMM via INT8 shader 25: C = A * dequant(B_i8, scale) */
            { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bq, bqs, gpu_q};
              wubumm_vk_dispatch(vk, 25, bufs, 4, p, 6, seq_padded, IH, 1); }
            { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bk, bks, gpu_k};
              wubumm_vk_dispatch(vk, 25, bufs, 4, p, 6, seq_padded, IH, 1); }
            { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bv, bvs, gpu_v};
              wubumm_vk_dispatch(vk, 25, bufs, 4, p, 6, seq_padded, IH, 1); }

            /* Attention */
            { union { float f; uint32_t u; } su; su.f = 1.0f/sqrtf((float)HD);
              uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)HEADS, (uint32_t)HD, su.u};
              wubumm_vk_buf_t *bufs[] = {gpu_q, gpu_k, gpu_v, gpu_a};
              wubumm_vk_dispatch(vk, 14, bufs, 4, p, 4, HEADS, seq_padded, 1); }

            /* Output projection: o = a @ bo^T (INT8 shader 25) */
            { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)H, (uint32_t)IH, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_a, bo, bos, gpu_o};
              wubumm_vk_dispatch(vk, 25, bufs, 4, p, 6, seq_padded, H, 1); }

            /* Attention residual: x = x + o */
            { uint32_t p[] = {(uint32_t)(seq_padded * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_o, gpu_x};
              wubumm_vk_dispatch(vk, 9, bufs, 3, p, 4, (seq_padded*H+255)/256, 1, 1); }

            /* Prepare gamma/beta for MLP branch (mode=1) using shader 19 */
            { uint32_t p[] = {0, 0, 0, 1, H};
              wubumm_vk_buf_t *bufs[] = {gpu_adaln_params, gpu_gamma_mlp, gpu_beta_mlp};
              wubumm_vk_dispatch(vk, 19, bufs, 3, p, 5, (H+255)/256, 1, 1); }

            /* Apply AdaLN modulation (shader 17): x = RMSNorm(x) * gamma + beta */
            { uint32_t p[] = {0, 0, 0, (uint32_t)seq_padded, H};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_gamma_mlp, gpu_beta_mlp};
              wubumm_vk_dispatch(vk, 17, bufs, 3, p, 5, seq_padded, 1, 1); }

            /* FFN gate/up projection (INT8 shader 25) */
            { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)FD, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bfg, bfgs, gpu_gate};
              wubumm_vk_dispatch(vk, 25, bufs, 4, p, 6, seq_padded, FD, 1); }
            { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)FD, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bf1, bf1s, gpu_up};
              wubumm_vk_dispatch(vk, 25, bufs, 4, p, 6, seq_padded, FD, 1); }

            /* Save FFN residual */
            { uint32_t p[] = {(uint32_t)(seq_padded * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_x, gpu_ff_res};
              wubumm_vk_dispatch(vk, 9, bufs, 3, p, 4, (seq_padded*H+255)/256, 1, 1); }

            /* SwiGLU: f = SiLU(gate) * up (shader 21) */
            { uint32_t p[] = {(uint32_t)(seq_padded * FD), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_gate, gpu_up, gpu_f};
              wubumm_vk_dispatch(vk, 21, bufs, 3, p, 4, (seq_padded*FD+255)/256, 1, 1); }

            /* Down projection: o = f @ bf2^T (INT8 shader 25) */
            { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)H, (uint32_t)FD, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_f, bf2, bf2s, gpu_o};
              wubumm_vk_dispatch(vk, 25, bufs, 4, p, 6, seq_padded, H, 1); }

            /* FFN residual: x = ff_res + o */
            { uint32_t p[] = {(uint32_t)(seq_padded * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_ff_res, gpu_o, gpu_x};
              wubumm_vk_dispatch(vk, 9, bufs, 3, p, 4, (seq_padded*H+255)/256, 1, 1); }

            if (bl % 10 == 0) printf("  Block %d done\n", bl);
        }
    }

    /* ---- Final layer ---- */
    printf("  Final layer...\n");
    float *cpu_w = (float*)malloc(VIDEO_CH * H * sizeof(float));
    float *cpu_b = (float*)malloc(VIDEO_CH * sizeof(float));
    float *cpu_n = (float*)malloc(H * sizeof(float));
    load_f32(dir, "final_layer_norm_weight.f32", cpu_n, H);
    load_f32(dir, "final_layer_video_out_weight.f32", cpu_w, VIDEO_CH * H);
    load_f32(dir, "final_layer_video_out_bias.f32", cpu_b, VIDEO_CH);

    wubumm_vk_buf_t *gpu_fn = wubumm_vk_buf_create(vk, H * sizeof(float), 0);
    wubumm_vk_buf_t *gpu_fw = wubumm_vk_buf_create(vk, VIDEO_CH * H * sizeof(float), 0);
    wubumm_vk_buf_t *gpu_fb = wubumm_vk_buf_create(vk, VIDEO_CH * sizeof(float), 0);
    wubumm_vk_buf_t *gpu_fo = wubumm_vk_buf_create(vk, (size_t)seq_padded * VIDEO_CH * sizeof(float), 0);

    wubumm_vk_buf_upload(vk, gpu_fn, cpu_n, H * sizeof(float));
    wubumm_vk_buf_upload(vk, gpu_fw, cpu_w, VIDEO_CH * H * sizeof(float));
    wubumm_vk_buf_upload(vk, gpu_fb, cpu_b, VIDEO_CH * sizeof(float));

    /* RMSNorm v2: per-row normalization (in-place on gpu_x) */
    { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)H, 0};
      wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_fn};
      wubumm_vk_dispatch(vk, 18, bufs, 2, p, 3, seq_padded, 1, 1); }

    /* GEMM: gpu_fo = gpu_x @ gpu_fw^T */
    { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)VIDEO_CH, (uint32_t)H, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_fw, gpu_fo};
      wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, seq_padded, VIDEO_CH, 1); }

    /* Add bias */
    { uint32_t p[] = {(uint32_t)(seq_padded * VIDEO_CH), 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {gpu_fo, gpu_fb, gpu_fo};
      wubumm_vk_dispatch(vk, 9, bufs, 3, p, 4, (seq_padded*VIDEO_CH+255)/256, 1, 1); }

    /* Download and save */
    float *result = (float*)malloc((size_t)seq_padded * VIDEO_CH * sizeof(float));
    wubumm_vk_buf_download(vk, gpu_fo, result, (size_t)seq_padded * VIDEO_CH * sizeof(float));

    FILE *f = fopen("build/h3_vk2_video_latents.bin", "wb");
    int od[2] = {seq_padded, VIDEO_CH};
    fwrite(od, sizeof(int), 2, f);
    fwrite(result, sizeof(float), (size_t)seq_padded * VIDEO_CH, f);
    fclose(f);

    int nz = 0; int nan_c = 0;
    for (int i = 0; i < seq_padded * VIDEO_CH; i++) { if (result[i]) nz++; if (result[i] != result[i]) nan_c++; }
    printf("  Saved! shape=[%d, %d], non-zero=%d, NaN=%d\n", seq_padded, VIDEO_CH, nz, nan_c);

    free(result); free(cpu_w); free(cpu_b); free(cpu_n);
    free(adaln_table); free(cpu_x);
    wubumm_vk2_destroy(vk);
    return 0;
}
