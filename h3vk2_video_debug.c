/* h3vk2_video_debug.c — Capture block-0 intermediates for verification */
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
#define HDIM    128
#define LAYERS  50
#define TE      8
#define VIDEO_CH 96
#define ADALN_SZ 32268
#define LATENT_C 24

#define LATENT_T    7
#define LATENT_H    16
#define LATENT_W    28
#define NUM_PATCHES (LATENT_T * (LATENT_H/2) * (LATENT_W/2))

static void load_f32(const char *dir, const char *name, float *dst, size_t n) {
    char path[1024]; snprintf(path, 1024, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); exit(1); }
    fread(dst, sizeof(float), n, f); fclose(f);
}

static void load_i8(const char *dir, const char *name, uint8_t *dst, size_t n) {
    char path[1024]; snprintf(path, 1024, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); exit(1); }
    fread(dst, 1, n, f); fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "Usage: %s <weights_dir> <num_steps>\n", argv[0]); return 1; }
    const char *dir = argv[1];
    int num_steps = atoi(argv[2]);
    if (num_steps < 1) num_steps = 1;

    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "FAIL: no Vulkan\n"); return 1; }

    size_t x_bytes = (size_t)NUM_PATCHES * H * sizeof(float);
    size_t qkv_bytes = (size_t)NUM_PATCHES * IH * sizeof(float);
    size_t ff_bytes = (size_t)NUM_PATCHES * FD * sizeof(float);
    size_t gate_bytes = H * sizeof(float);
    size_t wq_num = (size_t)IH * H;
    size_t wf_num = (size_t)FD * H;
    size_t wq_packed = wq_num / 4;
    size_t wf_packed = wf_num / 4;

    /* Activation buffers */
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

    /* AdaLN 6-param buffers */
    wubumm_vk_buf_t *gpu_s_msa = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_sc_msa = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_g_msa = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_s_mlp = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_sc_mlp = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_g_mlp = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_temb = wubumm_vk_buf_create(vk, TE * sizeof(float), 0);

    /* Weight buffers (host-visible) */
    wubumm_vk_buf_t *bq = wubumm_vk_buf_create(vk, wq_packed * 4, 1);
    wubumm_vk_buf_t *bqs = wubumm_vk_buf_create(vk, IH * 4, 1);
    wubumm_vk_buf_t *bk = wubumm_vk_buf_create(vk, wq_packed * 4, 1);
    wubumm_vk_buf_t *bks = wubumm_vk_buf_create(vk, IH * 4, 1);
    wubumm_vk_buf_t *bv = wubumm_vk_buf_create(vk, wq_packed * 4, 1);
    wubumm_vk_buf_t *bvs = wubumm_vk_buf_create(vk, IH * 4, 1);
    wubumm_vk_buf_t *bo = wubumm_vk_buf_create(vk, wq_packed * 4, 1);
    wubumm_vk_buf_t *bos = wubumm_vk_buf_create(vk, H * 4, 1);
    wubumm_vk_buf_t *bfg = wubumm_vk_buf_create(vk, wf_packed * 4, 1);
    wubumm_vk_buf_t *bfgs = wubumm_vk_buf_create(vk, FD * 4, 1);
    wubumm_vk_buf_t *bf1 = wubumm_vk_buf_create(vk, wf_packed * 4, 1);
    wubumm_vk_buf_t *bf1s = wubumm_vk_buf_create(vk, FD * 4, 1);
    wubumm_vk_buf_t *bf2 = wubumm_vk_buf_create(vk, wq_packed * 4, 1);
    wubumm_vk_buf_t *bf2s = wubumm_vk_buf_create(vk, H * 4, 1);
    wubumm_vk_buf_t *gpu_patch_w = wubumm_vk_buf_create(vk, H * VIDEO_CH * 4, 0);
    wubumm_vk_buf_t *gpu_patch_b = wubumm_vk_buf_create(vk, H * 4, 0);

    /* Load video_patch_proj */
    float *patch_w = (float*)malloc(H * VIDEO_CH * sizeof(float));
    float *patch_b = (float*)malloc(H * sizeof(float));
    load_f32(dir, "video_patch_proj_weight.f32", patch_w, H * VIDEO_CH);
    load_f32(dir, "video_patch_proj_bias.f32", patch_b, H);
    wubumm_vk_buf_upload(vk, gpu_patch_w, patch_w, H * VIDEO_CH * sizeof(float));
    wubumm_vk_buf_upload(vk, gpu_patch_b, patch_b, H * sizeof(float));

    /* Verify weight upload */
    {
        float *verify_w = (float*)malloc(H * VIDEO_CH * sizeof(float));
        wubumm_vk_buf_download(vk, gpu_patch_w, verify_w, H * VIDEO_CH * sizeof(float));
        double max_diff = 0;
        for (int i = 0; i < H * VIDEO_CH; i++) {
            double d = fabs(verify_w[i] - patch_w[i]);
            if (d > max_diff) max_diff = d;
        }
        printf("Weight upload verify: max_diff=%.8f\n", max_diff);
        free(verify_w);
    }

    free(patch_w); /* patch_b freed later after bias add */

    /* Initialize random latent */
    size_t latent_elems = LATENT_C * LATENT_T * LATENT_H * LATENT_W;
    float *latent = (float*)malloc(latent_elems * sizeof(float));
    srand(42);
    for (size_t i = 0; i < latent_elems; i++)
        latent[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    /* Patchify */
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

    /* Upload patches + video_patch_proj */
    wubumm_vk_buf_t *gpu_patches = wubumm_vk_buf_create(vk, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float), 0);
    wubumm_vk_buf_upload(vk, gpu_patches, patches, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
    free(patches);

    { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)H, (uint32_t)VIDEO_CH, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {gpu_patches, gpu_patch_w, gpu_x};
      wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, NUM_PATCHES, H, 1); }
    /* Save GEMM output BEFORE bias add for verification */
    {
        float *cpu_gemm_out = (float*)malloc(x_bytes);
        wubumm_vk_buf_download(vk, gpu_x, cpu_gemm_out, x_bytes);
        FILE *f = fopen("build/c11_gemm_out.bin", "wb");
        int od[] = {NUM_PATCHES, H};
        fwrite(od, sizeof(int), 2, f);
        fwrite(cpu_gemm_out, sizeof(float), (size_t)NUM_PATCHES * H, f);
        fclose(f);
        free(cpu_gemm_out);
        printf("  Saved GEMM output (before bias)\n");
    }

    /* Add bias on CPU (correct broadcasting) */
    {
        float *cpu_x_buf = (float*)malloc(x_bytes);
        wubumm_vk_buf_download(vk, gpu_x, cpu_x_buf, x_bytes);
        for (int i = 0; i < NUM_PATCHES; i++)
            for (int j = 0; j < H; j++)
                cpu_x_buf[i * H + j] += patch_b[j];
        wubumm_vk_buf_upload(vk, gpu_x, cpu_x_buf, x_bytes);
        free(cpu_x_buf);
    }
    free(patch_b); /* free AFTER use */

    /* Save video_patch_proj output for verification */
    {
        float *cpu_patch_out = (float*)malloc(x_bytes);
        wubumm_vk_buf_download(vk, gpu_x, cpu_patch_out, x_bytes);
        FILE *f = fopen("build/c11_patch_proj_out.bin", "wb");
        int od[] = {NUM_PATCHES, H};
        fwrite(od, sizeof(int), 2, f);
        fwrite(cpu_patch_out, sizeof(float), (size_t)NUM_PATCHES * H, f);
        fclose(f);
        free(cpu_patch_out);
        printf("  Saved video_patch_proj output\n");
    }

    printf("  Initialized. Running %d step(s)...\n", num_steps);
    fflush(stdout);

    int timesteps[] = {0, 341, 682, 1024};
    float *adaln_w = (float*)malloc(ADALN_SZ * TE * sizeof(float));

    for (int step = 0; step < num_steps; step++) {
        int t_idx = step < 4 ? timesteps[step] : timesteps[3];
        printf("  Step %d/%d (t=%d)\n", step+1, num_steps, t_idx);
        fflush(stdout);

        /* Time embedding: use adaln_t_table lookup (same as PyTorch) */
        static float *adaln_table = NULL;
        if (!adaln_table) {
            adaln_table = (float*)malloc(1025 * TE * sizeof(float));
            load_f32(dir, "adaln_t_table.f32", adaln_table, 1025 * TE);
        }
        float emb[TE];
        int t_idx_clamped = t_idx < 0 ? 0 : (t_idx > 1024 ? 1024 : t_idx);
        for (int i = 0; i < TE; i++)
            emb[i] = adaln_table[t_idx_clamped * TE + i];
        /* Apply SiLU activation (matching PyTorch AdalnProj.forward) */
        for (int i = 0; i < TE; i++)
            emb[i] = emb[i] / (1.0f + expf(-emb[i]));
        wubumm_vk_buf_upload(vk, gpu_temb, emb, TE * sizeof(float));

        for (int bl = 0; bl < LAYERS; bl++) {
            char wname[128];
            snprintf(wname, 128, "block_%d_adaln_video_w.f32", bl);
            load_f32(dir, wname, adaln_w, ADALN_SZ * TE);
            float *adaln_b = (float*)malloc(ADALN_SZ * sizeof(float));
            snprintf(wname, 128, "block_%d_adaln_video_b.f32", bl);
            load_f32(dir, wname, adaln_b, ADALN_SZ);

            float *params = (float*)malloc(ADALN_SZ * sizeof(float));
            for (int i = 0; i < ADALN_SZ; i++) {
                float sum = adaln_b[i];
                for (int k = 0; k < TE; k++)
                    sum += adaln_w[i * TE + k] * emb[k];
                params[i] = sum;
            }
            free(adaln_b);

            wubumm_vk_buf_upload(vk, gpu_s_msa, params + 0*H, gate_bytes);
            wubumm_vk_buf_upload(vk, gpu_sc_msa, params + 1*H, gate_bytes);
            wubumm_vk_buf_upload(vk, gpu_g_msa, params + 2*H, gate_bytes);
            wubumm_vk_buf_upload(vk, gpu_s_mlp, params + 3*H, gate_bytes);
            wubumm_vk_buf_upload(vk, gpu_sc_mlp, params + 4*H, gate_bytes);
            wubumm_vk_buf_upload(vk, gpu_g_mlp, params + 5*H, gate_bytes);
            free(params);

            size_t max_i8_size = wf_packed * 4 > wq_packed * 4 ? wf_packed * 4 : wq_packed * 4;
            uint8_t *i8buf = (uint8_t*)malloc(max_i8_size);
            float *fbuf = (float*)malloc(FD * 4);

            snprintf(wname, 128, "block_%d_q.i8", bl); load_i8(dir, wname, i8buf, wq_packed * 4);
            wubumm_vk_buf_upload(vk, bq, i8buf, wq_packed * 4);
            snprintf(wname, 128, "block_%d_q.scale", bl); load_f32(dir, wname, fbuf, IH);
            wubumm_vk_buf_upload(vk, bqs, fbuf, IH * 4);
            snprintf(wname, 128, "block_%d_k.i8", bl); load_i8(dir, wname, i8buf, wq_packed * 4);
            wubumm_vk_buf_upload(vk, bk, i8buf, wq_packed * 4);
            snprintf(wname, 128, "block_%d_k.scale", bl); load_f32(dir, wname, fbuf, IH);
            wubumm_vk_buf_upload(vk, bks, fbuf, IH * 4);
            snprintf(wname, 128, "block_%d_v.i8", bl); load_i8(dir, wname, i8buf, wq_packed * 4);
            wubumm_vk_buf_upload(vk, bv, i8buf, wq_packed * 4);
            snprintf(wname, 128, "block_%d_v.scale", bl); load_f32(dir, wname, fbuf, IH);
            wubumm_vk_buf_upload(vk, bvs, fbuf, IH * 4);
            snprintf(wname, 128, "block_%d_out.i8", bl); load_i8(dir, wname, i8buf, wq_packed * 4);
            wubumm_vk_buf_upload(vk, bo, i8buf, wq_packed * 4);
            snprintf(wname, 128, "block_%d_out.scale", bl); load_f32(dir, wname, fbuf, H);
            wubumm_vk_buf_upload(vk, bos, fbuf, H * 4);
            snprintf(wname, 128, "block_%d_ffg.i8", bl); load_i8(dir, wname, i8buf, wf_packed * 4);
            wubumm_vk_buf_upload(vk, bfg, i8buf, wf_packed * 4);
            snprintf(wname, 128, "block_%d_ffg.scale", bl); load_f32(dir, wname, fbuf, FD);
            wubumm_vk_buf_upload(vk, bfgs, fbuf, FD * 4);
            snprintf(wname, 128, "block_%d_ff1.i8", bl); load_i8(dir, wname, i8buf, wf_packed * 4);
            wubumm_vk_buf_upload(vk, bf1, i8buf, wf_packed * 4);
            snprintf(wname, 128, "block_%d_ff1.scale", bl); load_f32(dir, wname, fbuf, FD);
            wubumm_vk_buf_upload(vk, bf1s, fbuf, FD * 4);
            snprintf(wname, 128, "block_%d_ff2.i8", bl); load_i8(dir, wname, i8buf, wq_packed * 4);
            wubumm_vk_buf_upload(vk, bf2, i8buf, wq_packed * 4);
            snprintf(wname, 128, "block_%d_ff2.scale", bl); load_f32(dir, wname, fbuf, H);
            wubumm_vk_buf_upload(vk, bf2s, fbuf, H * 4);

            free(i8buf); free(fbuf);

            /* === ATTENTION BRANCH === */
            /* 1. norm1 + AdaLN modulate */
            { uint32_t p[] = {0, 0, 0, (uint32_t)NUM_PATCHES, H};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_sc_msa, gpu_s_msa};
              wubumm_vk_dispatch(vk, 17, bufs, 3, p, 5, NUM_PATCHES, 1, 1); }

            /* 2. QKV projections (INT8 raw GEMM = shader 26) */
            /* SAVE modulate output at block 0 */
            if (bl == 0) {
                printf("    Saving modulate...\n"); fflush(stdout);
                float *cpu_modulate = (float*)malloc(x_bytes);
                wubumm_vk_buf_download(vk, gpu_x, cpu_modulate, x_bytes);
                FILE *f = fopen("build/c11_bl0_modulate.bin", "wb");
                int od[] = {NUM_PATCHES, H};
                fwrite(od, sizeof(int), 2, f);
                fwrite(cpu_modulate, sizeof(float), (size_t)NUM_PATCHES * H, f);
                fclose(f);
                free(cpu_modulate);
                printf("    Saved modulate\n"); fflush(stdout);
            }
            { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bq, bqs, gpu_q};
              wubumm_vk_dispatch(vk, 26, bufs, 4, p, 6, NUM_PATCHES, IH, 1); }
            { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bk, bks, gpu_k};
              wubumm_vk_dispatch(vk, 26, bufs, 4, p, 6, NUM_PATCHES, IH, 1); }
            { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bv, bvs, gpu_v};
              wubumm_vk_dispatch(vk, 26, bufs, 4, p, 6, NUM_PATCHES, IH, 1); }

            /* 3. Attention (CPU fallback) */
            float *cpu_q = (float*)malloc(qkv_bytes);
            float *cpu_k = (float*)malloc(qkv_bytes);
            float *cpu_v = (float*)malloc(qkv_bytes);
            wubumm_vk_buf_download(vk, gpu_q, cpu_q, qkv_bytes);
            wubumm_vk_buf_download(vk, gpu_k, cpu_k, qkv_bytes);
            wubumm_vk_buf_download(vk, gpu_v, cpu_v, qkv_bytes);

            /* SAVE Q, K, V at block 0 */
            if (bl == 0) {
                FILE *f;
                int od_qkv[] = {NUM_PATCHES, IH};
                f = fopen("build/c11_bl0_q.bin", "wb");
                fwrite(od_qkv, sizeof(int), 2, f);
                fwrite(cpu_q, sizeof(float), (size_t)NUM_PATCHES * IH, f);
                fclose(f);
                f = fopen("build/c11_bl0_k.bin", "wb");
                fwrite(od_qkv, sizeof(int), 2, f);
                fwrite(cpu_k, sizeof(float), (size_t)NUM_PATCHES * IH, f);
                fclose(f);
                f = fopen("build/c11_bl0_v.bin", "wb");
                fwrite(od_qkv, sizeof(int), 2, f);
                fwrite(cpu_v, sizeof(float), (size_t)NUM_PATCHES * IH, f);
                fclose(f);
            }

            float *attn_out = (float*)malloc(qkv_bytes);
            float *scores = (float*)malloc((size_t)NUM_PATCHES * NUM_PATCHES * sizeof(float));

            for (int h = 0; h < HEADS; h++) {
                for (int qi = 0; qi < NUM_PATCHES; qi++) {
                    float max_s = -1e30f;
                    for (int kj = 0; kj < NUM_PATCHES; kj++) {
                        float dot = 0.0f;
                        for (int d = 0; d < HDIM; d++) {
                            dot += cpu_q[qi * IH + h * HDIM + d] * cpu_k[kj * IH + h * HDIM + d];
                        }
                        float s = dot / sqrtf((float)HDIM);
                        scores[qi * NUM_PATCHES + kj] = s;
                        if (s > max_s) max_s = s;
                    }
                    float sum_w = 0.0f;
                    for (int kj = 0; kj < NUM_PATCHES; kj++) {
                        float w = expf(scores[qi * NUM_PATCHES + kj] - max_s);
                        scores[qi * NUM_PATCHES + kj] = w;
                        sum_w += w;
                    }
                    float inv_sum = 1.0f / sum_w;
                    for (int d = 0; d < HDIM; d++) {
                        float val = 0.0f;
                        for (int kj = 0; kj < NUM_PATCHES; kj++) {
                            val += scores[qi * NUM_PATCHES + kj] * cpu_v[kj * IH + h * HDIM + d];
                        }
                        attn_out[qi * IH + h * HDIM + d] = val * inv_sum;
                    }
                }
            }

            free(scores);
            free(cpu_q); free(cpu_k); free(cpu_v);

            wubumm_vk_buf_t *gpu_attn_buf = wubumm_vk_buf_create(vk, qkv_bytes, 0);
            wubumm_vk_buf_upload(vk, gpu_attn_buf, attn_out, qkv_bytes);
            free(attn_out);

            /* 4. Output projection */
            { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)H, (uint32_t)IH, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_attn_buf, bo, bos, gpu_o};
              wubumm_vk_dispatch(vk, 26, bufs, 4, p, 6, NUM_PATCHES, H, 1); }

            /* 5. Gated residual */
            { uint32_t p[] = {(uint32_t)(NUM_PATCHES * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_g_msa, gpu_o, gpu_temp};
              wubumm_vk_dispatch(vk, 8, bufs, 3, p, 4, (NUM_PATCHES*H+255)/256, 1, 1); }
            { uint32_t p[] = {(uint32_t)(NUM_PATCHES * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_temp, gpu_x};
              wubumm_vk_dispatch(vk, 9, bufs, 3, p, 4, (NUM_PATCHES*H+255)/256, 1, 1); }

            /* === MLP BRANCH === */
            /* 6. norm2 + AdaLN modulate */
            { uint32_t p[] = {0, 0, 0, (uint32_t)NUM_PATCHES, H};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_sc_mlp, gpu_s_mlp};
              wubumm_vk_dispatch(vk, 17, bufs, 3, p, 5, NUM_PATCHES, 1, 1); }

            /* 7. FFN gate + up */
            { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)FD, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bfg, bfgs, gpu_gate};
              wubumm_vk_dispatch(vk, 26, bufs, 4, p, 6, NUM_PATCHES, FD, 1); }
            { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)FD, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bf1, bf1s, gpu_up};
              wubumm_vk_dispatch(vk, 26, bufs, 4, p, 6, NUM_PATCHES, FD, 1); }

            /* 8. SwiGLU */
            { uint32_t p[] = {(uint32_t)(NUM_PATCHES * FD), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_gate, gpu_up, gpu_ff};
              wubumm_vk_dispatch(vk, 21, bufs, 3, p, 4, (NUM_PATCHES*FD+255)/256, 1, 1); }

            /* 9. FFN down */
            { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)H, (uint32_t)FD, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_ff, bf2, bf2s, gpu_o};
              wubumm_vk_dispatch(vk, 26, bufs, 4, p, 6, NUM_PATCHES, H, 1); }

            /* 10. Gated residual */
            { uint32_t p[] = {(uint32_t)(NUM_PATCHES * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_g_mlp, gpu_o, gpu_temp};
              wubumm_vk_dispatch(vk, 8, bufs, 3, p, 4, (NUM_PATCHES*H+255)/256, 1, 1); }
            { uint32_t p[] = {(uint32_t)(NUM_PATCHES * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_temp, gpu_x};
              wubumm_vk_dispatch(vk, 9, bufs, 3, p, 4, (NUM_PATCHES*H+255)/256, 1, 1); }

            /* === SAVE INTERMEDIATES AT BLOCK 0 === */
            if (bl == 0) {
                printf("    Saving block 0 intermediates...\n");
                fflush(stdout);

                /* Download x (after block 0) */
                float *cpu_x = (float*)malloc(x_bytes);
                wubumm_vk_buf_download(vk, gpu_x, cpu_x, x_bytes);

                /* Save as numpy */
                FILE *f = fopen("build/c11_bl0_after_mlp.bin", "wb");
                int od[] = {NUM_PATCHES, H};
                fwrite(od, sizeof(int), 2, f);
                fwrite(cpu_x, sizeof(float), (size_t)NUM_PATCHES * H, f);
                fclose(f);
                printf("    Saved build/c11_bl0_after_mlp.bin\n");
                fflush(stdout);

                /* Also download Q, K, V, attn_out for comparison */
                float *cpu_attn = (float*)malloc(qkv_bytes);
                wubumm_vk_buf_download(vk, gpu_attn_buf, cpu_attn, qkv_bytes);
                f = fopen("build/c11_bl0_attn_out.bin", "wb");
                int od2[] = {NUM_PATCHES, IH};
                fwrite(od2, sizeof(int), 2, f);
                fwrite(cpu_attn, sizeof(float), (size_t)NUM_PATCHES * IH, f);
                fclose(f);
                free(cpu_attn);

                /* Download gpu_o (output projection) */
                float *cpu_o = (float*)malloc(x_bytes);
                wubumm_vk_buf_download(vk, gpu_o, cpu_o, x_bytes);
                f = fopen("build/c11_bl0_out_proj.bin", "wb");
                fwrite(od, sizeof(int), 2, f);
                fwrite(cpu_o, sizeof(float), (size_t)NUM_PATCHES * H, f);
                fclose(f);
                free(cpu_o);

                free(cpu_x);
            }

            if (bl % 10 == 0) { printf("    Block %d\n", bl); fflush(stdout); }
        }
    }

    /* === Final layer === */
    printf("  Final layer...\n");
    fflush(stdout);

    float *final_w = (float*)malloc(VIDEO_CH * H * sizeof(float));
    float *final_b = (float*)malloc(VIDEO_CH * sizeof(float));
    float *final_n = (float*)malloc(H * sizeof(float));
    load_f32(dir, "final_layer_norm_weight.f32", final_n, H);
    load_f32(dir, "final_layer_video_out_weight.f32", final_w, VIDEO_CH * H);
    load_f32(dir, "final_layer_video_out_bias.f32", final_b, VIDEO_CH);

    wubumm_vk_buf_t *gpu_fn = wubumm_vk_buf_create(vk, H * 4, 0);
    wubumm_vk_buf_t *gpu_fw = wubumm_vk_buf_create(vk, VIDEO_CH * H * 4, 0);
    wubumm_vk_buf_t *gpu_fb = wubumm_vk_buf_create(vk, VIDEO_CH * 4, 0);
    wubumm_vk_buf_t *gpu_fo = wubumm_vk_buf_create(vk, (size_t)NUM_PATCHES * VIDEO_CH * 4, 0);

    wubumm_vk_buf_upload(vk, gpu_fn, final_n, H * 4);
    wubumm_vk_buf_upload(vk, gpu_fw, final_w, VIDEO_CH * H * 4);
    wubumm_vk_buf_upload(vk, gpu_fb, final_b, VIDEO_CH * 4);

    { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)H, 0};
      wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_fn};
      wubumm_vk_dispatch(vk, 18, bufs, 2, p, 3, NUM_PATCHES, 1, 1); }
    { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)VIDEO_CH, (uint32_t)H, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_fw, gpu_fo};
      wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, NUM_PATCHES, VIDEO_CH, 1); }
    /* Add bias on CPU (correct broadcasting) */
    {
        float *cpu_fo = (float*)malloc((size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
        wubumm_vk_buf_download(vk, gpu_fo, cpu_fo, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
        for (int i = 0; i < NUM_PATCHES; i++)
            for (int j = 0; j < VIDEO_CH; j++)
                cpu_fo[i * VIDEO_CH + j] += final_b[j];
        wubumm_vk_buf_upload(vk, gpu_fo, cpu_fo, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
        free(cpu_fo);
    }
    free(final_b);

    float *result = (float*)malloc((size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
    wubumm_vk_buf_download(vk, gpu_fo, result, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));

    float *latent_out = (float*)calloc(latent_elems, sizeof(float));
    pidx = 0;
    for (int t = 0; t < LATENT_T; t++) {
        for (int h = 0; h < LATENT_H; h += 2) {
            for (int w = 0; w < LATENT_W; w += 2) {
                int idx = 0;
                for (int c = 0; c < LATENT_C; c++)
                    for (int dh = 0; dh < 2; dh++)
                        for (int dw = 0; dw < 2; dw++)
                            latent_out[((size_t)c * LATENT_T + t) * LATENT_H * LATENT_W + (h+dh) * LATENT_W + (w+dw)] = result[pidx * VIDEO_CH + idx++];
                pidx++;
            }
        }
    }

    int nz = 0, nan_c = 0;
    for (size_t i = 0; i < latent_elems; i++) {
        if (latent_out[i] != 0.0f) nz++;
        if (latent_out[i] != latent_out[i]) nan_c++;
    }
    printf("  Output: shape=[24,7,16,28] non-zero=%d/%zu NaN=%d\n", nz, latent_elems, nan_c);

    FILE *f = fopen("build/h3_video_latent_v3.bin", "wb");
    int od[] = {LATENT_C, LATENT_T, LATENT_H, LATENT_W};
    fwrite(od, sizeof(int), 4, f);
    fwrite(latent_out, sizeof(float), latent_elems, f);
    fclose(f);
    printf("  Saved: build/h3_video_latent_v3.bin\n");

    free(result); free(latent_out);
    free(final_w); free(final_n);
    free(adaln_w);

    return 0;
}
