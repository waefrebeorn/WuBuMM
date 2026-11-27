/*
 * h3vk2_v3.c — H3 DiT GPU Pipeline v3: All weights pre-loaded to GPU
 * Eliminates per-step disk I/O by loading all 50 blocks' weights once at startup.
 *
 * Build: cl /O2 /std:c11 /Isrc /IC:\VulkanSDK\1.4.357.0\Include /Fe:build\h3vk2_v3.exe h3vk2_v3.c /link C:\VulkanSDK\1.4.357.0\Lib\vulkan-1.lib
 * Usage: h3vk2_v3.exe <weights_dir> <text_embeddings_file> <seq_len> <num_steps>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "wubumm_vk2.h"

#define H       5376
#define IH      7168
#define FD      14336
#define HEADS   56
#define HD      128
#define LAYERS  50
#define TE      8
#define VIDEO_CH 96
#define ADALN_SZ 32268

static void load_f32(const char *dir, const char *name, float *dst, size_t n) {
    char path[1024]; snprintf(path, 1024, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); exit(1); }
    size_t rd = fread(dst, sizeof(float), n, f);
    fclose(f);
    if (rd != n) { fprintf(stderr, "FAIL: %s (read %zu of %zu)\n", path, rd, n); exit(1); }
}

static void load_i8(const char *dir, const char *name, int8_t *dst, size_t n) {
    char path[1024]; snprintf(path, 1024, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); exit(1); }
    size_t rd = fread(dst, 1, n, f);
    fclose(f);
    if (rd != n) { fprintf(stderr, "FAIL: %s (read %zu of %zu)\n", path, rd, n); exit(1); }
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
    int64_t wq_sz = (int64_t)IH * H;
    int64_t wf_sz = (int64_t)FD * H;

    /* ---- Activation buffers ---- */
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
    wubumm_vk_buf_t *gpu_norm  = wubumm_vk_buf_create(vk, x_sz, 0);

    /* ---- AdaLN buffers ---- */
    wubumm_vk_buf_t *gpu_temb = wubumm_vk_buf_create(vk, TE * sizeof(float), 0);
    wubumm_vk_buf_t *gpu_adaln_params = wubumm_vk_buf_create(vk, ADALN_SZ * sizeof(float), 0);
    wubumm_vk_buf_t *gpu_gamma_msa = wubumm_vk_buf_create(vk, H * sizeof(float), 0);
    wubumm_vk_buf_t *gpu_beta_msa = wubumm_vk_buf_create(vk, H * sizeof(float), 0);
    wubumm_vk_buf_t *gpu_gamma_mlp = wubumm_vk_buf_create(vk, H * sizeof(float), 0);
    wubumm_vk_buf_t *gpu_beta_mlp = wubumm_vk_buf_create(vk, H * sizeof(float), 0);
    fprintf(stderr, "  buffers OK\n"); fflush(stderr);

    /* ---- Pre-load ALL block weights into GPU memory ---- */
    fprintf(stderr, "  Pre-loading %d blocks to GPU...\n", LAYERS); fflush(stderr);
    
    typedef struct {
        wubumm_vk_buf_t *bq, *bk, *bv, *bo;
        wubumm_vk_buf_t *bf1, *bfg, *bf2;
        wubumm_vk_buf_t *adaln_w, *adaln_b;
    } BlockWeights;
    
    BlockWeights *blocks = (BlockWeights*)calloc(LAYERS, sizeof(BlockWeights));
    int8_t *tmp_i8 = (int8_t*)malloc(wq_sz > wf_sz ? wq_sz : wf_sz);
    float *tmp_f32 = (float*)malloc((IH > FD ? IH : FD) * sizeof(float));
    float *dequant_buf = (float*)malloc((wq_sz > wf_sz ? wq_sz : wf_sz) * sizeof(float));
    
    for (int bl = 0; bl < LAYERS; bl++) {
        /* QKV + output weights */
        blocks[bl].bq = wubumm_vk_buf_create(vk, wq_sz * sizeof(float), 0);
        blocks[bl].bk = wubumm_vk_buf_create(vk, wq_sz * sizeof(float), 0);
        blocks[bl].bv = wubumm_vk_buf_create(vk, wq_sz * sizeof(float), 0);
        blocks[bl].bo = wubumm_vk_buf_create(vk, wq_sz * sizeof(float), 0);
        blocks[bl].bf1 = wubumm_vk_buf_create(vk, wf_sz * sizeof(float), 0);
        blocks[bl].bfg = wubumm_vk_buf_create(vk, wf_sz * sizeof(float), 0);
        blocks[bl].bf2 = wubumm_vk_buf_create(vk, wf_sz * sizeof(float), 0);
        
        char name[128];
        
        /* Q */
        snprintf(name, 128, "block_%d_q.i8", bl);
        load_i8(dir, name, tmp_i8, wq_sz);
        snprintf(name, 128, "block_%d_q.scale", bl);
        load_f32(dir, name, tmp_f32, IH);
        for (int64_t i = 0; i < wq_sz; i++) dequant_buf[i] = (float)(int32_t)tmp_i8[i] * tmp_f32[i / H];
        wubumm_vk_buf_upload(vk, blocks[bl].bq, dequant_buf, wq_sz * sizeof(float));
        
        /* K */
        snprintf(name, 128, "block_%d_k.i8", bl);
        load_i8(dir, name, tmp_i8, wq_sz);
        snprintf(name, 128, "block_%d_k.scale", bl);
        load_f32(dir, name, tmp_f32, IH);
        for (int64_t i = 0; i < wq_sz; i++) dequant_buf[i] = (float)(int32_t)tmp_i8[i] * tmp_f32[i / H];
        wubumm_vk_buf_upload(vk, blocks[bl].bk, dequant_buf, wq_sz * sizeof(float));
        
        /* V */
        snprintf(name, 128, "block_%d_v.i8", bl);
        load_i8(dir, name, tmp_i8, wq_sz);
        snprintf(name, 128, "block_%d_v.scale", bl);
        load_f32(dir, name, tmp_f32, IH);
        for (int64_t i = 0; i < wq_sz; i++) dequant_buf[i] = (float)(int32_t)tmp_i8[i] * tmp_f32[i / H];
        wubumm_vk_buf_upload(vk, blocks[bl].bv, dequant_buf, wq_sz * sizeof(float));
        
        /* Output: weight [H, IH], scale has H elements, stride = IH */
        snprintf(name, 128, "block_%d_out.i8", bl);
        load_i8(dir, name, tmp_i8, wq_sz);
        snprintf(name, 128, "block_%d_out.scale", bl);
        load_f32(dir, name, tmp_f32, H);
        for (int64_t i = 0; i < wq_sz; i++) dequant_buf[i] = (float)(int32_t)tmp_i8[i] * tmp_f32[i / IH];
        wubumm_vk_buf_upload(vk, blocks[bl].bo, dequant_buf, wq_sz * sizeof(float));
        
        /* FFN gate */
        snprintf(name, 128, "block_%d_ffg.i8", bl);
        load_i8(dir, name, tmp_i8, wf_sz);
        snprintf(name, 128, "block_%d_ffg.scale", bl);
        load_f32(dir, name, tmp_f32, FD);
        for (int64_t i = 0; i < wf_sz; i++) dequant_buf[i] = (float)(int32_t)tmp_i8[i] * tmp_f32[i / H];
        wubumm_vk_buf_upload(vk, blocks[bl].bfg, dequant_buf, wf_sz * sizeof(float));
        
        /* FFN up */
        snprintf(name, 128, "block_%d_ff1.i8", bl);
        load_i8(dir, name, tmp_i8, wf_sz);
        snprintf(name, 128, "block_%d_ff1.scale", bl);
        load_f32(dir, name, tmp_f32, FD);
        for (int64_t i = 0; i < wf_sz; i++) dequant_buf[i] = (float)(int32_t)tmp_i8[i] * tmp_f32[i / H];
        wubumm_vk_buf_upload(vk, blocks[bl].bf1, dequant_buf, wf_sz * sizeof(float));
        
        /* FFN down: weight [H, FD], scale has H elements, stride = FD */
        snprintf(name, 128, "block_%d_ff2.i8", bl);
        load_i8(dir, name, tmp_i8, wf_sz);
        snprintf(name, 128, "block_%d_ff2.scale", bl);
        load_f32(dir, name, tmp_f32, H);
        for (int64_t i = 0; i < wf_sz; i++) dequant_buf[i] = (float)(int32_t)tmp_i8[i] * tmp_f32[i / FD];
        wubumm_vk_buf_upload(vk, blocks[bl].bf2, dequant_buf, wf_sz * sizeof(float));
        
        /* AdaLN weights */
        blocks[bl].adaln_w = wubumm_vk_buf_create(vk, ADALN_SZ * TE * sizeof(float), 0);
        blocks[bl].adaln_b = wubumm_vk_buf_create(vk, ADALN_SZ * sizeof(float), 0);
        float *adaln_w_cpu = (float*)malloc(ADALN_SZ * TE * sizeof(float));
        float *adaln_b_cpu = (float*)malloc(ADALN_SZ * sizeof(float));
        snprintf(name, 128, "block_%d_adaln_video_w.f32", bl);
        load_f32("build/h3_adaln_weights", name, adaln_w_cpu, ADALN_SZ * TE);
        snprintf(name, 128, "block_%d_adaln_video_b.f32", bl);
        load_f32("build/h3_adaln_weights", name, adaln_b_cpu, ADALN_SZ);
        wubumm_vk_buf_upload(vk, blocks[bl].adaln_w, adaln_w_cpu, ADALN_SZ * TE * sizeof(float));
        wubumm_vk_buf_upload(vk, blocks[bl].adaln_b, adaln_b_cpu, ADALN_SZ * sizeof(float));
        free(adaln_w_cpu); free(adaln_b_cpu);
        
        if (bl % 10 == 0) fprintf(stderr, "    block %d/%d loaded\n", bl, LAYERS);
    }
    fprintf(stderr, "  All blocks loaded to GPU\n"); fflush(stderr);
    free(tmp_i8); free(tmp_f32); free(dequant_buf);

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
    srand(42);
    for (int i = (size_t)text_tokens * H; i < (size_t)seq_padded * H; i++)
        cpu_x[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f * 14.6f;
    wubumm_vk_buf_upload(vk, gpu_x, cpu_x, x_sz);

    /* ---- Load AdaLN t_table ---- */
    float *adaln_table = (float*)malloc(1025 * TE * sizeof(float));
    load_f32("build/h3_adaln_weights", "adaln_t_table.f32", adaln_table, 1025 * TE);

    /* ---- Final layer weights ---- */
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

    /* ---- Denoising loop ---- */
    fprintf(stderr, "Starting denoising loop...\n"); fflush(stderr);
    for (int step = 0; step < num_steps; step++) {
        printf("Step %d/%d\n", step+1, num_steps);
        
        /* Compute timestep embedding */
        float t = (float)step / (num_steps > 1 ? num_steps - 1 : 1);
        int t_idx = (int)(t * 1024);
        if (t_idx > 1024) t_idx = 1024;
        float emb[TE];
        memcpy(emb, adaln_table + t_idx * TE, TE * sizeof(float));
        wubumm_vk_buf_upload(vk, gpu_temb, emb, TE * sizeof(float));

        for (int bl = 0; bl < LAYERS; bl++) {
            BlockWeights *bw = &blocks[bl];
            
            /* Compute AdaLN params: params = temb @ W^T + b */
            { uint32_t p[] = {ADALN_SZ, TE, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_temb, bw->adaln_w, gpu_adaln_params};
              wubumm_vk_dispatch(vk, 1, bufs, 3, p, 4, (ADALN_SZ+255)/256, 1, 1); }
            { uint32_t p[] = {ADALN_SZ, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_adaln_params, bw->adaln_b, gpu_adaln_params};
              wubumm_vk_dispatch(vk, 9, bufs, 3, p, 4, (ADALN_SZ+255)/256, 1, 1); }

            /* Prepare gamma/beta for MSA branch (mode=0) */
            { uint32_t p[] = {0, 0, 0, 0, H};
              wubumm_vk_buf_t *bufs[] = {gpu_adaln_params, gpu_gamma_msa, gpu_beta_msa};
              wubumm_vk_dispatch(vk, 19, bufs, 3, p, 5, (H+255)/256, 1, 1); }

            /* Apply AdaLN modulation (shader 17) */
            { uint32_t p[] = {0, 0, 0, (uint32_t)seq_padded, H};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_gamma_msa, gpu_beta_msa};
              wubumm_vk_dispatch(vk, 17, bufs, 3, p, 5, seq_padded, 1, 1); }

            /* QKV GEMM (shader 20) */
            { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bw->bq, gpu_q};
              wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, seq_padded, IH, 1); }
            { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bw->bk, gpu_k};
              wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, seq_padded, IH, 1); }
            { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bw->bv, gpu_v};
              wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, seq_padded, IH, 1); }

            /* Attention (shader 14) */
            { union { float f; uint32_t u; } su; su.f = 1.0f/sqrtf((float)HD);
              uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)HEADS, (uint32_t)HD, su.u};
              wubumm_vk_buf_t *bufs[] = {gpu_q, gpu_k, gpu_v, gpu_a};
              wubumm_vk_dispatch(vk, 14, bufs, 4, p, 4, HEADS, seq_padded, 1); }

            /* Output projection */
            { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)H, (uint32_t)IH, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_a, bw->bo, gpu_o};
              wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, seq_padded, H, 1); }

            /* Attention residual */
            { uint32_t p[] = {(uint32_t)(seq_padded * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_o, gpu_x};
              wubumm_vk_dispatch(vk, 9, bufs, 3, p, 4, (seq_padded*H+255)/256, 1, 1); }

            /* Prepare gamma/beta for MLP branch (mode=1) */
            { uint32_t p[] = {0, 0, 0, 1, H};
              wubumm_vk_buf_t *bufs[] = {gpu_adaln_params, gpu_gamma_mlp, gpu_beta_mlp};
              wubumm_vk_dispatch(vk, 19, bufs, 3, p, 5, (H+255)/256, 1, 1); }

            /* Apply AdaLN modulation */
            { uint32_t p[] = {0, 0, 0, (uint32_t)seq_padded, H};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_gamma_mlp, gpu_beta_mlp};
              wubumm_vk_dispatch(vk, 17, bufs, 3, p, 5, seq_padded, 1, 1); }

            /* FFN gate/up */
            { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)FD, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bw->bfg, gpu_gate};
              wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, seq_padded, FD, 1); }
            { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)FD, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bw->bf1, gpu_up};
              wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, seq_padded, FD, 1); }

            /* Save FFN residual */
            { uint32_t p[] = {(uint32_t)(seq_padded * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_x, gpu_ff_res};
              wubumm_vk_dispatch(vk, 9, bufs, 3, p, 4, (seq_padded*H+255)/256, 1, 1); }

            /* SwiGLU (shader 21) */
            { uint32_t p[] = {(uint32_t)(seq_padded * FD), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_gate, gpu_up, gpu_f};
              wubumm_vk_dispatch(vk, 21, bufs, 3, p, 4, (seq_padded*FD+255)/256, 1, 1); }

            /* Down projection */
            { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)H, (uint32_t)FD, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_f, bw->bf2, gpu_o};
              wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, seq_padded, H, 1); }

            /* FFN residual */
            { uint32_t p[] = {(uint32_t)(seq_padded * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_ff_res, gpu_o, gpu_x};
              wubumm_vk_dispatch(vk, 9, bufs, 3, p, 4, (seq_padded*H+255)/256, 1, 1); }

            if (bl % 10 == 0) printf("  Block %d done\n", bl);
        }
    }

    /* ---- Final layer ---- */
    printf("  Final layer...\n");
    
    /* RMSNorm (in-place on gpu_x) */
    { uint32_t p[] = {(uint32_t)seq_padded, (uint32_t)H, 0};
      wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_fn};
      wubumm_vk_dispatch(vk, 18, bufs, 2, p, 3, seq_padded, 1, 1); }

    /* GEMM */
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

    free(result); free(cpu_w); free(cpu_b); free(cpu_n); free(adaln_table); free(cpu_x);
    wubumm_vk2_destroy(vk);
    return 0;
}
