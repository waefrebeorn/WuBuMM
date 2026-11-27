/*
 * h3vk2_video.c — H3 DiT GPU Pipeline v3.1: Video with self-attention
 * 
 * Complete DiT block:
 *   1. norm1 + AdaLN modulate (MSA)
 *   2. QKV projection (INT8 GEMM)
 *   3. Attention (shader 14)
 *   4. Output projection (INT8 GEMM)
 *   5. Gated residual: x += gate_msa * out
 *   6. norm2 + AdaLN modulate (MLP)
 *   7. FFN gate/up (INT8 GEMM x2)
 *   8. SwiGLU
 *   9. FFN down (INT8 GEMM)
 *   10. Gated residual: x += gate_mlp * ffn_out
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
#define HDIM    128
#define LAYERS  50
#define TE      8
#define VIDEO_CH 96
#define ADALN_SZ  (6 * H)  // 32256 = 6 params × 5376 hidden
#define LATENT_C 24

#define LATENT_T    7
#define LATENT_H    16
#define LATENT_W    28
#define NUM_PATCHES (LATENT_T * (LATENT_H/2) * (LATENT_W/2))  /* 784 */
#define MAX_TEXT_LEN  128
#define TEXT_DIM_OUT  5376   /* condition_proj output dim = H */


/* Box-Muller Gaussian PRNG (seedable, matches np.random.randn with same seed concept) */
static unsigned int _gauss_seed;
static unsigned int _gauss_next(void) {
    _gauss_seed = _gauss_seed * 1103515245u + 12345u;
    return (_gauss_seed >> 16) & 0x7FFF;
}
static float gauss_rand(void) {
    float u1, u2;
    do { u1 = (float)_gauss_next() / 32768.0f; } while (u1 <= 0.0001f);
    u2 = (float)_gauss_next() / 32768.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * 3.14159265f * u2);
}

static void load_f32(const char *dir, const char *name, float *dst, size_t n) {
    char path[1024]; snprintf(path, 1024, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); exit(1); }
    fread(dst, sizeof(float), n, f);
    fclose(f);
}

static void load_i8(const char *dir, const char *name, uint8_t *dst, size_t n) {
    char path[1024]; snprintf(path, 1024, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); exit(1); }
    fread(dst, 1, n, f);
    fclose(f);
}

int main(int argc, char **argv) {
    fprintf(stderr, "DEBUG: main() started, Gaussian noise version\n");
    fflush(stderr);
    if (argc < 3) { fprintf(stderr, "Usage: %s <weights_dir> <num_steps>\n", argv[0]); return 1; }
    const char *dir = argv[1];
    int num_steps = atoi(argv[2]);
    if (num_steps < 1) num_steps = 1;

    printf("=== H3 Video DiT v3.1 (with attention) ===\n");
    printf("  Patches: %d, Steps: %d\n", NUM_PATCHES, num_steps);
    fflush(stdout);

    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    fprintf(stderr, "VK context created\n"); fflush(stderr);
    if (!vk) { fprintf(stderr, "FAIL: no Vulkan\n"); return 1; }

    /* Load text conditioning embeddings if provided */
    int text_len = 0;
    float *text_embeddings = NULL;
    if (argc > 3) {
        /* Load text embeddings from file: [text_len, 5376] */
        FILE *tf = fopen(argv[3], "rb");
        if (tf) {
            int thdr[2];
            fread(thdr, sizeof(int), 2, tf);
            text_len = thdr[0];
            fprintf(stderr, "  Text conditioning: %d tokens\n", text_len);
            fflush(stderr);
            text_embeddings = (float*)malloc((size_t)text_len * TEXT_DIM_OUT * sizeof(float));
            fread(text_embeddings, sizeof(float), (size_t)text_len * TEXT_DIM_OUT, tf);
            fclose(tf);
        } else {
            fprintf(stderr, "  WARNING: cannot open text file %s\n", argv[3]);
            fflush(stderr);
        }
    }
    int total_tokens = NUM_PATCHES + text_len;
    fprintf(stderr, "  Total tokens: %d (video) + %d (text) = %d\n", NUM_PATCHES, text_len, total_tokens);
    fflush(stderr);


    size_t x_bytes = (size_t)total_tokens * H * sizeof(float);
    size_t qkv_bytes = (size_t)total_tokens * IH * sizeof(float);
    size_t ff_bytes = (size_t)total_tokens * FD * sizeof(float);
    size_t gate_bytes = H * sizeof(float);
    size_t wq_num = (size_t)IH * H;  /* raw INT8 count */
    size_t wf_num = (size_t)FD * H;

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
    /* QK norm + RoPE: cos_sin buffer [total_tokens * ROPE_DIM] */
    wubumm_vk_buf_t *gpu_cos_sin = wubumm_vk_buf_create(vk, (size_t)total_tokens * 96 * sizeof(float), 0);

    /* AdaLN 6-param buffers */
    wubumm_vk_buf_t *gpu_s_msa = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_sc_msa = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_g_msa = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_s_mlp = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_sc_mlp = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_g_mlp = wubumm_vk_buf_create(vk, gate_bytes, 0);
    wubumm_vk_buf_t *gpu_temb = wubumm_vk_buf_create(vk, TE * sizeof(float), 0);

    /* Weight buffers */
    size_t wq_packed = wq_num / 4;
    size_t wf_packed = wf_num / 4;
    /* Weight buffers — device-local for correct shader access */
    wubumm_vk_buf_t *bq   = wubumm_vk_buf_create(vk, wq_packed * 4, 0);
    wubumm_vk_buf_t *bqs  = wubumm_vk_buf_create(vk, IH * 4, 0);
    wubumm_vk_buf_t *bk   = wubumm_vk_buf_create(vk, wq_packed * 4, 0);
    wubumm_vk_buf_t *bks  = wubumm_vk_buf_create(vk, IH * 4, 0);
    wubumm_vk_buf_t *bv   = wubumm_vk_buf_create(vk, wq_packed * 4, 0);
    wubumm_vk_buf_t *bvs  = wubumm_vk_buf_create(vk, IH * 4, 0);
    wubumm_vk_buf_t *bo   = wubumm_vk_buf_create(vk, wq_packed * 4, 0);
    wubumm_vk_buf_t *bos  = wubumm_vk_buf_create(vk, H * 4, 0);
    wubumm_vk_buf_t *bfg  = wubumm_vk_buf_create(vk, wf_packed * 4, 0);
    wubumm_vk_buf_t *bfgs = wubumm_vk_buf_create(vk, FD * 4, 0);
    wubumm_vk_buf_t *bf1  = wubumm_vk_buf_create(vk, wf_packed * 4, 0);
    wubumm_vk_buf_t *bf1s = wubumm_vk_buf_create(vk, FD * 4, 0);
    wubumm_vk_buf_t *bf2  = wubumm_vk_buf_create(vk, wq_packed * 4, 0);
    wubumm_vk_buf_t *bf2s = wubumm_vk_buf_create(vk, H * 4, 0);
    wubumm_vk_buf_t *gpu_patch_w = wubumm_vk_buf_create(vk, H * VIDEO_CH * 4, 0);
    wubumm_vk_buf_t *gpu_patch_b = wubumm_vk_buf_create(vk, H * 4, 0);

    if (!gpu_x || !gpu_q || !gpu_k || !gpu_v || !gpu_attn || !gpu_o) {
        fprintf(stderr, "FAIL: buffers\n"); return 1;
    }
    fprintf(stderr, "  buffers created OK\n"); fflush(stderr);

    /* Load video_patch_proj */
    fprintf(stderr, "  loading patch proj from %s\n", dir); fflush(stderr);
    float *patch_w = (float*)malloc(H * VIDEO_CH * sizeof(float));
    float *patch_b = (float*)malloc(H * sizeof(float));
    fprintf(stderr, "  calling load_f32 for weight...\n"); fflush(stderr);
    load_f32(dir, "video_patch_proj_weight.f32", patch_w, H * VIDEO_CH);
    fprintf(stderr, "  weight loaded\n"); fflush(stderr);
    load_f32(dir, "video_patch_proj_bias.f32", patch_b, H);
    fprintf(stderr, "  patch proj loaded OK\n"); fflush(stderr);
    wubumm_vk_buf_upload(vk, gpu_patch_w, patch_w, H * VIDEO_CH * sizeof(float));
    wubumm_vk_buf_upload(vk, gpu_patch_b, patch_b, H * sizeof(float));
    free(patch_w); /* patch_b freed later after bias add */

    /* Initialize random latent [24, 7, 16, 28] with Gaussian noise */
    /* Matching reference: np.random.randn * 14.6 */
    size_t latent_elems = LATENT_C * LATENT_T * LATENT_H * LATENT_W;
    float *latent = (float*)malloc(latent_elems * sizeof(float));
    _gauss_seed = 42;
    for (size_t i = 0; i < latent_elems; i++)
        latent[i] = gauss_rand() * 14.6f;
    // Write raw noise to file for verification
    { FILE *fn = fopen("build/noise_debug.bin", "wb");
      if (fn) { fwrite(latent, sizeof(float), 100, fn); fclose(fn); } }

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

    /* gpu_x = patches @ patch_w^T */
    { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)H, (uint32_t)VIDEO_CH, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {gpu_patches, gpu_patch_w, gpu_x};
      wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, NUM_PATCHES, H, 1); }

    /* Add text embeddings at the beginning of the sequence */
    if (text_len > 0 && text_embeddings) {
        /* Upload text embeddings to positions [0, text_len) of gpu_x */
        wubumm_vk_buf_upload(vk, gpu_x, text_embeddings, (size_t)text_len * H * sizeof(float));
        fprintf(stderr, "  Text embeddings uploaded to positions [0, %d)\n", text_len);
        fflush(stderr);
        /* Save a copy for re-upload each step (gpu_x gets modified in-place) */
        float *text_emb_backup = (float*)malloc((size_t)text_len * H * sizeof(float));
        memcpy(text_emb_backup, text_embeddings, (size_t)text_len * H * sizeof(float));
        free(text_embeddings);
    } else {
        float *text_emb_backup = NULL;
    }

    /* Add bias on CPU (shader 9 doesn't broadcast 1D->2D) */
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

    printf("  Initialized. Running %d step(s)...\n", num_steps);
    fflush(stdout);

    /* Denoising loop — flow_shift=12.0 schedule (from Maestro reference)
     * sigma = shift*base / (1+(shift-1)*base), base=linspace(1,0,n+1)
     * adaln_t_table indexed by sigma*1024 */
    int timesteps_4[] = {1024, 996, 945, 819};  /* 4 eval: sigma=[1.0,0.973,0.923,0.8] */
    int timesteps_5[] = {1024, 1007, 973, 914, 819};
    int timesteps_6[] = {1024, 1011, 980, 936, 868, 768};
    int *t_ptr = timesteps_4; int t_count = 4;
    if (num_steps >= 6) { t_ptr = timesteps_6; t_count = 6; }
    else if (num_steps >= 5) { t_ptr = timesteps_5; t_count = 5; }

    float *adaln_w = (float*)malloc(ADALN_SZ * TE * sizeof(float));
    wubumm_vk_buf_t *gpu_attn_buf = wubumm_vk_buf_create(vk, qkv_bytes, 0); /* persistent, reused per block */

    for (int step = 0; step < num_steps && step < t_count; step++) {
        int t_idx = t_ptr[step];
        printf("  Step %d/%d (t=%d)\n", step+1, num_steps, t_idx);
        fflush(stdout);

        /* Time embedding (sinusoidal) */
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

        /* Precompute cos_sin for QK RoPE (once per step, same for all blocks) */
        {
            float rope_inv_freq[16];
            for (int i = 0; i < 16; i++)
                rope_inv_freq[i] = 1.0f / powf(10000.0f, (2.0f * i) / 96.0f);
            float *cos_sin = (float*)malloc((size_t)total_tokens * 96 * sizeof(float));
            for (int n = 0; n < total_tokens; n++) {
                float pos[3];
                if (n < text_len) {
                    pos[0] = 0.0f; pos[1] = 0.0f; pos[2] = 0.0f;
                } else {
                    int vn = n - text_len;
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

        /* 50 DiT blocks */
        for (int bl = 0; bl < LAYERS; bl++) {
            fprintf(stderr, "  Block %d: loading weights...\n", bl); fflush(stderr);
            /* Load AdaLN weights */
            char wname[128];
            snprintf(wname, 128, "block_%d_adaln_video_w.f32", bl);
            load_f32(dir, wname, adaln_w, ADALN_SZ * TE);
            float *adaln_b = (float*)malloc(ADALN_SZ * sizeof(float));
            snprintf(wname, 128, "block_%d_adaln_video_b.f32", bl);
            load_f32(dir, wname, adaln_b, ADALN_SZ);

            /* Compute AdaLN params on CPU */
            float *params = (float*)malloc(ADALN_SZ * sizeof(float));
            if (!params) { fprintf(stderr, "FAIL: malloc params\n"); exit(1); }
            for (int i = 0; i < ADALN_SZ; i++) {
                float sum = adaln_b[i];
                for (int k = 0; k < TE; k++)
                    sum += adaln_w[i * TE + k] * emb[k];
                params[i] = sum;
            }
            free(adaln_b);

            /* Load INT8 weights */
            size_t max_i8_size = wf_packed * 4 > wq_packed * 4 ? wf_packed * 4 : wq_packed * 4;
            uint8_t *i8buf = (uint8_t*)malloc(max_i8_size);
            float *fbuf = (float*)malloc(FD * 4);
            if (!i8buf || !fbuf) { fprintf(stderr, "FAIL: malloc i8buf(%zu) fbuf(%zu)\n", max_i8_size, (size_t)FD*4); exit(1); }

            /* Load all weights into memory first */
            snprintf(wname, 128, "block_%d_q.i8", bl); load_i8(dir, wname, i8buf, wq_packed * 4);
            snprintf(wname, 128, "block_%d_q.scale", bl); load_f32(dir, wname, fbuf, IH);
            snprintf(wname, 128, "block_%d_k.i8", bl); load_i8(dir, wname, i8buf, wq_packed * 4);
            snprintf(wname, 128, "block_%d_k.scale", bl); load_f32(dir, wname, fbuf, IH);
            snprintf(wname, 128, "block_%d_v.i8", bl); load_i8(dir, wname, i8buf, wq_packed * 4);
            snprintf(wname, 128, "block_%d_v.scale", bl); load_f32(dir, wname, fbuf, IH);
            snprintf(wname, 128, "block_%d_out.i8", bl); load_i8(dir, wname, i8buf, wq_packed * 4);
            snprintf(wname, 128, "block_%d_out.scale", bl); load_f32(dir, wname, fbuf, H);
            snprintf(wname, 128, "block_%d_ffg.i8", bl); load_i8(dir, wname, i8buf, wf_packed * 4);
            snprintf(wname, 128, "block_%d_ffg.scale", bl); load_f32(dir, wname, fbuf, FD);
            snprintf(wname, 128, "block_%d_ff1.i8", bl); load_i8(dir, wname, i8buf, wf_packed * 4);
            snprintf(wname, 128, "block_%d_ff1.scale", bl); load_f32(dir, wname, fbuf, FD);
            snprintf(wname, 128, "block_%d_ff2.i8", bl); load_i8(dir, wname, i8buf, wq_packed * 4);
            snprintf(wname, 128, "block_%d_ff2.scale", bl); load_f32(dir, wname, fbuf, H);

            /* Upload 6 AdaLN param vectors */
            wubumm_vk_buf_upload(vk, gpu_s_msa, params + 0*H, gate_bytes);
            wubumm_vk_buf_upload(vk, gpu_sc_msa, params + 1*H, gate_bytes);
            wubumm_vk_buf_upload(vk, gpu_g_msa, params + 2*H, gate_bytes);
            wubumm_vk_buf_upload(vk, gpu_s_mlp, params + 3*H, gate_bytes);
            wubumm_vk_buf_upload(vk, gpu_sc_mlp, params + 4*H, gate_bytes);
            wubumm_vk_buf_upload(vk, gpu_g_mlp, params + 5*H, gate_bytes);
            free(params);
            fprintf(stderr, "    AdaLN uploaded OK\n"); fflush(stderr);

            /* Upload QKV weights */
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

            fprintf(stderr, "    Block %d: starting attention branch...\n", bl); fflush(stderr);

            snprintf(wname, 128, "block_%d_out.i8", bl); load_i8(dir, wname, i8buf, wq_packed * 4);
            wubumm_vk_buf_upload(vk, bo, i8buf, wq_packed * 4);
            snprintf(wname, 128, "block_%d_out.scale", bl); load_f32(dir, wname, fbuf, H);
            wubumm_vk_buf_upload(vk, bos, fbuf, H * 4);

            fprintf(stderr, "    Loading FFN weights...\n"); fflush(stderr);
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
            fprintf(stderr, "    Block %d: norm1+modulate...\n", bl); fflush(stderr);
            /* 1. norm1 + AdaLN modulate */
            { uint32_t p[] = {0, 0, 0, (uint32_t)total_tokens, H};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_sc_msa, gpu_s_msa};
              wubumm_vk_dispatch(vk, 17, bufs, 3, p, 5, total_tokens, 1, 1); }

            fprintf(stderr, "    Block %d: QKV GEMM...\n", bl); fflush(stderr);
            /* 2. QKV projections (INT8 GEMM) */
            { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bq, bqs, gpu_q};
              wubumm_vk_dispatch(vk, 26, bufs, 4, p, 6, total_tokens, IH, 1); }
            { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bk, bks, gpu_k};
              wubumm_vk_dispatch(vk, 26, bufs, 4, p, 6, total_tokens, IH, 1); }
            { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)IH, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bv, bvs, gpu_v};
              wubumm_vk_dispatch(vk, 26, bufs, 4, p, 6, total_tokens, IH, 1); }

            fprintf(stderr, "    Block %d: QK norm + RoPE...\n", bl); fflush(stderr);

            /* 2b. Download Q and K, apply per-head RMSNorm + RoPE on CPU */
            {
                int N_patch = total_tokens;
                int nH = HEADS;
                int nD = HDIM;
                int ROPE_DIM = 96;
                int ih = HEADS * HDIM;
                size_t qk_bytes = (size_t)total_tokens * ih * sizeof(float);
                float *cpu_q = (float*)malloc(qk_bytes);
                float *cpu_k = (float*)malloc(qk_bytes);
                float rope_inv_freq[16];

                wubumm_vk_buf_download(vk, gpu_q, cpu_q, qk_bytes);
                wubumm_vk_buf_download(vk, gpu_k, cpu_k, qk_bytes);

                /* Precompute inv_freq */
                for (int i = 0; i < 16; i++)
                    rope_inv_freq[i] = 1.0f / powf(10000.0f, (2.0f * i) / (float)ROPE_DIM);

                /* Apply QK norm + RoPE */
                for (int n = 0; n < N_patch; n++) {
                    float pos[3];
                    if (n < text_len) {
                        pos[0] = 0.0f; pos[1] = 0.0f; pos[2] = 0.0f;
                    } else {
                        int vn = n - text_len;
                        int t = vn / (8 * 14);
                        int rem = vn % (8 * 14);
                        int hp = rem / 14;
                        int wp = rem % 14;
                        pos[0] = 2.0f * (t + 0.5f) / 7.0f - 1.0f;
                        pos[1] = 2.0f * (hp + 0.5f) / 8.0f - 1.0f;
                        pos[2] = 2.0f * (wp + 0.5f) / 14.0f - 1.0f;
                    }
                    for (int h = 0; h < nH; h++) {
                        int base = n * ih + h * nD;
                        float ss_q = 0.0f, ss_k = 0.0f;
                        for (int d = 0; d < nD; d++) {
                            ss_q += cpu_q[base + d] * cpu_q[base + d];
                            ss_k += cpu_k[base + d] * cpu_k[base + d];
                        }
                        float scale_q = 1.0f / sqrtf(ss_q / nD + 1e-5f);
                        float scale_k = 1.0f / sqrtf(ss_k / nD + 1e-5f);
                        for (int d = 0; d < nD; d++) {
                            cpu_q[base + d] *= scale_q;
                            cpu_k[base + d] *= scale_k;
                        }
                        for (int ax = 0; ax < 3; ax++) {
                            for (int f = 0; f < 16; f++) {
                                float angle = 2.0f * 3.14159265f * pos[ax] * rope_inv_freq[f];
                                float c = cosf(angle), s = sinf(angle);
                                int d0 = ax * 32 + f, d1 = d0 + 16;
                                float q0 = cpu_q[base+d0], q1 = cpu_q[base+d1];
                                float k0 = cpu_k[base+d0], k1 = cpu_k[base+d1];
                                cpu_q[base+d0] = q0*c - q1*s;
                                cpu_q[base+d1] = q1*c + q0*s;
                                cpu_k[base+d0] = k0*c - k1*s;
                                cpu_k[base+d1] = k1*c + k0*s;
                            }
                        }
                    }
                }

                wubumm_vk_buf_upload(vk, gpu_q, cpu_q, qk_bytes);
                wubumm_vk_buf_upload(vk, gpu_k, cpu_k, qk_bytes);
                free(cpu_q); free(cpu_k);
            }

            fprintf(stderr, "    Block %d: GPU attention (v6 chunked)...\n", bl); fflush(stderr);

            /* 3. Attention (GPU shader 26 = v6 chunked) */
            /* Split N=800 into 4 chunks of 200 to avoid TDR */
            {
                int N = total_tokens;
                int chunk_N = 200;
                int n_chunks = (N + chunk_N - 1) / chunk_N;
                size_t qk_bytes = (size_t)N * IH * sizeof(float);

                for (int c = 0; c < n_chunks; c++) {
                    int start_q = c * chunk_N;
                    int end_q = start_q + chunk_N;
                    if (end_q > N) end_q = N;
                    uint32_t p[] = {(uint32_t)start_q, (uint32_t)end_q, (uint32_t)HEADS, (uint32_t)HDIM, (uint32_t)IH, (uint32_t)N};
                    wubumm_vk_buf_t *bufs[] = {gpu_q, gpu_k, gpu_v, gpu_attn_buf};
                    wubumm_vk_dispatch(vk, 24, bufs, 4, p, 6, end_q - start_q, HEADS, 1);
                }
            }

            /* 4. Output projection (INT8 GEMM) */
            { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)H, (uint32_t)IH, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_attn_buf, bo, bos, gpu_o};
              wubumm_vk_dispatch(vk, 26, bufs, 4, p, 6, total_tokens, H, 1); }

            /* 5. Gated residual: x += gate_msa * o */
            { uint32_t p[] = {(uint32_t)(total_tokens * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_g_msa, gpu_o, gpu_temp};
              wubumm_vk_dispatch(vk, 8, bufs, 3, p, 4, (total_tokens*H+255)/256, 1, 1); }
            { uint32_t p[] = {(uint32_t)(total_tokens * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_temp, gpu_x};
              wubumm_vk_dispatch(vk, 9, bufs, 3, p, 4, (total_tokens*H+255)/256, 1, 1); }

            /* === MLP BRANCH === */
            /* 6. norm2 + AdaLN modulate */
            { uint32_t p[] = {0, 0, 0, (uint32_t)total_tokens, H};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_sc_mlp, gpu_s_mlp};
              wubumm_vk_dispatch(vk, 17, bufs, 3, p, 5, total_tokens, 1, 1); }

            /* 7. FFN gate + up */
            { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)FD, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bfg, bfgs, gpu_gate};
              wubumm_vk_dispatch(vk, 26, bufs, 4, p, 6, total_tokens, FD, 1); }
            { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)FD, (uint32_t)H, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, bf1, bf1s, gpu_up};
              wubumm_vk_dispatch(vk, 26, bufs, 4, p, 6, total_tokens, FD, 1); }

            /* 8. SwiGLU */
            { uint32_t p[] = {(uint32_t)(total_tokens * FD), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_gate, gpu_up, gpu_ff};
              wubumm_vk_dispatch(vk, 21, bufs, 3, p, 4, (total_tokens*FD+255)/256, 1, 1); }

            /* 9. FFN down */
            { uint32_t p[] = {(uint32_t)total_tokens, (uint32_t)H, (uint32_t)FD, 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_ff, bf2, bf2s, gpu_o};
              wubumm_vk_dispatch(vk, 26, bufs, 4, p, 6, total_tokens, H, 1); }

            /* 10. Gated residual */
            { uint32_t p[] = {(uint32_t)(total_tokens * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_g_mlp, gpu_o, gpu_temp};
              wubumm_vk_dispatch(vk, 8, bufs, 3, p, 4, (total_tokens*H+255)/256, 1, 1); }
            { uint32_t p[] = {(uint32_t)(total_tokens * H), 0, 0, 0};
              wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_temp, gpu_x};
              wubumm_vk_dispatch(vk, 9, bufs, 3, p, 4, (total_tokens*H+255)/256, 1, 1); }

            if (bl % 10 == 0) { printf("    Block %d\n", bl); fflush(stderr); }
        }
    }

    /* === Final layer === */
    printf("  Final layer...\n");
    fflush(stderr);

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

    /* RMSNorm */
    { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)H, 0};
      wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_fn};
      wubumm_vk_dispatch(vk, 18, bufs, 2, p, 3, NUM_PATCHES, 1, 1); }

    /* GEMM */
    { uint32_t p[] = {(uint32_t)NUM_PATCHES, (uint32_t)VIDEO_CH, (uint32_t)H, 0, 0, 0};
      wubumm_vk_buf_t *bufs[] = {gpu_x, gpu_fw, gpu_fo};
      wubumm_vk_dispatch(vk, 20, bufs, 3, p, 6, NUM_PATCHES, VIDEO_CH, 1); }

    /* Bias (CPU broadcasting: shader 9 doesn't broadcast 1D->2D) */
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

    /* Download */
    float *result = (float*)malloc((size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
    wubumm_vk_buf_download(vk, gpu_fo, result, (size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));

    /* Unpatchify */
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

    const char *out_file = (argc > 4) ? argv[4] : "build/h3_video_latent_v2.bin";
    FILE *f = fopen(out_file, "wb");
    int od[] = {LATENT_C, LATENT_T, LATENT_H, LATENT_W};
    fwrite(od, sizeof(int), 4, f);
    fwrite(latent_out, sizeof(float), latent_elems, f);
    fclose(f);
    printf("  Saved: %s\n", out_file);

    free(result); free(latent_out);
    free(final_w); free(final_n);
    free(adaln_w);

    return 0;
}
