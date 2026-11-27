/**
 * Block-0 CPU reference computation.
 * Uses C rand() seed 42 to match the GPU pipeline exactly.
 * Computes: patch_proj -> modulate -> QKV -> attn -> out_proj -> gated_residual -> MLP -> output
 * Saves all intermediates for comparison with GPU pipeline.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#define NUM_PATCHES 784
#define H 5376
#define IH 7168
#define VIDEO_CH 96
#define HDIM 128
#define HEADS 56
#define ADALN_SZ 32268
#define TE 5120
#define LATENT_C 24
#define LATENT_T 7
#define LATENT_H 16
#define LATENT_W 28
#define FD 14336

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

static void save_bin(const char *name, float *data, int rows, int cols) {
    FILE *f = fopen(name, "wb");
    int dims[2] = {rows, cols};
    fwrite(dims, sizeof(int), 2, f);
    fwrite(data, sizeof(float), (size_t)rows * cols, f);
    fclose(f);
    printf("  Saved %s: [%d,%d]\n", name, rows, cols);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <weights_dir>\n", argv[0]); return 1; }
    const char *dir = argv[1];

    printf("=== Block-0 CPU Reference ===\n");

    /* 1. Generate latent with C rand (same as GPU pipeline) */
    size_t latent_elems = LATENT_C * LATENT_T * LATENT_H * LATENT_W;
    float *latent = (float*)malloc(latent_elems * sizeof(float));
    srand(42);
    for (size_t i = 0; i < latent_elems; i++)
        latent[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    /* 2. Patchify */
    float *patches = (float*)malloc((size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
    int pidx = 0;
    for (int t = 0; t < LATENT_T; t++)
        for (int h = 0; h < LATENT_H; h += 2)
            for (int w = 0; w < LATENT_W; w += 2) {
                int idx = 0;
                for (int c = 0; c < LATENT_C; c++)
                    for (int dh = 0; dh < 2; dh++)
                        for (int dw = 0; dw < 2; dw++)
                            patches[pidx * VIDEO_CH + idx++] = latent[((size_t)c * LATENT_T + t) * LATENT_H * LATENT_W + (h+dh) * LATENT_W + (w+dw)];
                pidx++;
            }
    free(latent);
    printf("Patches: %d\n", pidx);

    /* 3. video_patch_proj: output = patches @ weight.T + bias */
    float *pw = (float*)malloc((size_t)H * VIDEO_CH * sizeof(float));
    float *pb = (float*)malloc(H * sizeof(float));
    load_f32(dir, "video_patch_proj_weight.f32", pw, H * VIDEO_CH);
    load_f32(dir, "video_patch_proj_bias.f32", pb, H);

    size_t x_elems = (size_t)NUM_PATCHES * H;
    float *x = (float*)malloc(x_elems * sizeof(float));
    for (int row = 0; row < NUM_PATCHES; row++)
        for (int col = 0; col < H; col++) {
            float sum = pb[col];
            for (int k = 0; k < VIDEO_CH; k++)
                sum += patches[row * VIDEO_CH + k] * pw[col * VIDEO_CH + k];
            x[row * H + col] = sum;
        }
    free(patches); free(pw); free(pb);
    printf("Patch proj: [0,0]=%.6f [0,1]=%.6f\n", x[0], x[1]);
    save_bin("build/ref_bl0_patch_proj_c.bin", x, NUM_PATCHES, H);

    /* 4. AdaLN params */
    float *adaln_w = (float*)malloc((size_t)ADALN_SZ * TE * sizeof(float));
    float *adaln_b = (float*)malloc(ADALN_SZ * sizeof(float));
    char wname[128];
    snprintf(wname, 128, "block_%d_adaln_video_w.f32", 0);
    load_f32(dir, wname, adaln_w, ADALN_SZ * TE);
    snprintf(wname, 128, "block_%d_adaln_video_b.f32", 0);
    load_f32(dir, wname, adaln_b, ADALN_SZ);

    /* Time embedding: t_idx=0, use adaln_t_table */
    float *adaln_table = (float*)malloc(1025 * TE * sizeof(float));
    load_f32(dir, "adaln_t_table.f32", adaln_table, 1025 * TE);
    float *emb = &adaln_table[0]; /* t_idx=0 */
    /* Apply SiLU activation (matching PyTorch AdalnProj.forward) */
    for (int i = 0; i < TE; i++)
        emb[i] = emb[i] / (1.0f + expf(-emb[i]));

    /* params = adaln_w @ emb + adaln_b */
    float *params = (float*)malloc(ADALN_SZ * sizeof(float));
    for (int i = 0; i < ADALN_SZ; i++) {
        float sum = adaln_b[i];
        for (int k = 0; k < TE; k++)
            sum += adaln_w[i * TE + k] * emb[k];
        params[i] = sum;
    }
    /* Debug: print first few params */
    printf("  CPU AdaLN params[0:5] = %.6f %.6f %.6f %.6f %.6f\n",
           params[0], params[1], params[2], params[3], params[4]);
    printf("  CPU emb_silu[0:8] = %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
           emb[0], emb[1], emb[2], emb[3], emb[4], emb[5], emb[6], emb[7]);
    printf("  CPU adaln_w[0:8] = %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
           adaln_w[0], adaln_w[1], adaln_w[2], adaln_w[3], adaln_w[4], adaln_w[5], adaln_w[6], adaln_w[7]);
    printf("  CPU adaln_b[0:5] = %.6f %.6f %.6f %.6f %.6f\n",
           adaln_b[0], adaln_b[1], adaln_b[2], adaln_b[3], adaln_b[4]);
    /* Manual dot product */
    float manual = adaln_b[0];
    for (int k = 0; k < 8; k++)
        manual += adaln_w[k] * emb[k];
    printf("  CPU manual params[0] = %.6f\n", manual);
    free(adaln_w); free(adaln_b); free(adaln_table);

    /* Extract s_msa, sc_msa, gate_msa, s_mlp, sc_mlp, gate_mlp */
    float *s_msa = params + 0*H;
    float *sc_msa = params + 1*H;
    float *g_msa = params + 2*H;
    float *s_mlp = params + 3*H;
    float *sc_mlp = params + 4*H;
    float *g_mlp = params + 5*H;

    /* 5. Modulate (attention): output = (1 + sc_msa) * RMSNorm(x) + s_msa */
    float *modulated = (float*)malloc(x_elems * sizeof(float));
    for (int row = 0; row < NUM_PATCHES; row++) {
        float sq_sum = 0;
        for (int col = 0; col < H; col++)
            sq_sum += x[row * H + col] * x[row * H + col];
        float rms = sqrtf(sq_sum / (float)H + 1e-5f);
        for (int col = 0; col < H; col++)
            modulated[row * H + col] = (1.0f + sc_msa[col]) * (x[row * H + col] / rms) + s_msa[col];
    }
    printf("Modulate: [0,0]=%.6f [0,1]=%.6f\n", modulated[0], modulated[1]);
    save_bin("build/ref_bl0_modulate_c.bin", modulated, NUM_PATCHES, H);

    /* 6. QKV projections (INT8 raw: float(int8) * scale) */
    size_t wq_num = IH * H / 4; /* packed INT4? No, INT8 with 4:1 packing? */
    /* Actually the .i8 files are INT8 packed as [IH, H/4] with 4 values per uint32? */
    /* Let me check the file sizes */
    /* block_0_q.i8: should be IH * H bytes for INT8 */
    size_t qkv_elems = (size_t)NUM_PATCHES * IH;
    float *q = (float*)malloc(qkv_elems * sizeof(float));
    float *k = (float*)malloc(qkv_elems * sizeof(float));
    float *v = (float*)malloc(qkv_elems * sizeof(float));

    /* Load Q weight: [IH, H] INT8 + scale [IH] */
    uint8_t *q_i8 = (uint8_t*)malloc((size_t)IH * H);
    float *q_scale = (float*)malloc(IH * sizeof(float));
    load_i8(dir, "block_0_q.i8", q_i8, (size_t)IH * H);
    load_f32(dir, "block_0_q.scale", q_scale, IH);

    /* The gemm_i8_raw shader does: float_val = float(int8_val) */
    /* NOT float(int8) * scale. The scale is metadata, not used in raw mode. */
    for (int row = 0; row < NUM_PATCHES; row++)
        for (int col = 0; col < IH; col++) {
            float sum = 0;
            for (int kk = 0; kk < H; kk++)
                sum += modulated[row * H + kk] * (float)(int8_t)q_i8[col * H + kk];
            q[row * IH + col] = sum;
        }
    free(q_i8); free(q_scale);

    /* Load K weight */
    uint8_t *k_i8 = (uint8_t*)malloc((size_t)IH * H);
    float *k_scale = (float*)malloc(IH * sizeof(float));
    load_i8(dir, "block_0_k.i8", k_i8, (size_t)IH * H);
    load_f32(dir, "block_0_k.scale", k_scale, IH);

    for (int row = 0; row < NUM_PATCHES; row++)
        for (int col = 0; col < IH; col++) {
            float sum = 0;
            for (int kk = 0; kk < H; kk++)
                sum += modulated[row * H + kk] * (float)(int8_t)k_i8[col * H + kk];
            k[row * IH + col] = sum;
        }
    free(k_i8); free(k_scale);

    /* Load V weight */
    uint8_t *v_i8 = (uint8_t*)malloc((size_t)IH * H);
    float *v_scale = (float*)malloc(IH * sizeof(float));
    load_i8(dir, "block_0_v.i8", v_i8, (size_t)IH * H);
    load_f32(dir, "block_0_v.scale", v_scale, IH);

    for (int row = 0; row < NUM_PATCHES; row++)
        for (int col = 0; col < IH; col++) {
            float sum = 0;
            for (int kk = 0; kk < H; kk++)
                sum += modulated[row * H + kk] * (float)(int8_t)v_i8[col * H + kk];
            v[row * IH + col] = sum;
        }
    free(v_i8); free(v_scale);

    printf("QKV done: Q[0,0]=%.6f K[0,0]=%.6f V[0,0]=%.6f\n", q[0], k[0], v[0]);
    save_bin("build/ref_bl0_q_c.bin", q, NUM_PATCHES, IH);
    save_bin("build/ref_bl0_k_c.bin", k, NUM_PATCHES, IH);
    save_bin("build/ref_bl0_v_c.bin", v, NUM_PATCHES, IH);

    /* 7. Attention (multi-head, scaled dot-product) */
    float *attn_out = (float*)calloc(qkv_elems, sizeof(float));
    float *scores = (float*)malloc((size_t)NUM_PATCHES * NUM_PATCHES * sizeof(float));

    for (int h = 0; h < HEADS; h++) {
        for (int qi = 0; qi < NUM_PATCHES; qi++) {
            float max_s = -1e30f;
            for (int kj = 0; kj < NUM_PATCHES; kj++) {
                float dot = 0;
                for (int d = 0; d < HDIM; d++)
                    dot += q[qi * IH + h * HDIM + d] * k[kj * IH + h * HDIM + d];
                float s = dot / sqrtf((float)HDIM);
                scores[qi * NUM_PATCHES + kj] = s;
                if (s > max_s) max_s = s;
            }
            float sum_w = 0;
            for (int kj = 0; kj < NUM_PATCHES; kj++) {
                float w = expf(scores[qi * NUM_PATCHES + kj] - max_s);
                scores[qi * NUM_PATCHES + kj] = w;
                sum_w += w;
            }
            float inv_sum = 1.0f / sum_w;
            for (int d = 0; d < HDIM; d++) {
                float val = 0;
                for (int kj = 0; kj < NUM_PATCHES; kj++)
                    val += scores[qi * NUM_PATCHES + kj] * v[kj * IH + h * HDIM + d];
                attn_out[qi * IH + h * HDIM + d] = val * inv_sum;
            }
        }
    }
    free(scores);
    printf("Attn out: [0,0]=%.6f\n", attn_out[0]);
    save_bin("build/ref_bl0_attn_out_c.bin", attn_out, NUM_PATCHES, IH);

    /* 8. Output projection: attn_out @ out_weight.T */
    uint8_t *o_i8 = (uint8_t*)malloc((size_t)H * IH);
    float *o_scale = (float*)malloc(H * sizeof(float));
    load_i8(dir, "block_0_out.i8", o_i8, (size_t)H * IH);
    load_f32(dir, "block_0_out.scale", o_scale, H);

    float *out_proj = (float*)malloc(x_elems * sizeof(float));
    for (int row = 0; row < NUM_PATCHES; row++)
        for (int col = 0; col < H; col++) {
            float sum = 0;
            for (int kk = 0; kk < IH; kk++)
                sum += attn_out[row * IH + kk] * (float)(int8_t)o_i8[col * IH + kk];
            out_proj[row * H + col] = sum;
        }
    free(o_i8); free(o_scale); free(attn_out);
    printf("Out proj: [0,0]=%.6f\n", out_proj[0]);
    save_bin("build/ref_bl0_out_proj_c.bin", out_proj, NUM_PATCHES, H);

    /* 9. Gated residual: x = x + gate_msa * out_proj */
    float *after_attn = (float*)malloc(x_elems * sizeof(float));
    for (int i = 0; i < (int)x_elems; i++)
        after_attn[i] = x[i] + g_msa[i % H] * out_proj[i];
    free(out_proj);
    printf("After attn: [0,0]=%.6f\n", after_attn[0]);
    save_bin("build/ref_bl0_after_attn_c.bin", after_attn, NUM_PATCHES, H);

    /* 10. MLP norm2 + modulate */
    float *mlp_mod = (float*)malloc(x_elems * sizeof(float));
    for (int row = 0; row < NUM_PATCHES; row++) {
        float sq_sum = 0;
        for (int col = 0; col < H; col++)
            sq_sum += after_attn[row * H + col] * after_attn[row * H + col];
        float rms = sqrtf(sq_sum / (float)H + 1e-5f);
        for (int col = 0; col < H; col++)
            mlp_mod[row * H + col] = (1.0f + sc_mlp[col]) * (after_attn[row * H + col] / rms) + s_mlp[col];
    }
    save_bin("build/ref_bl0_mlp_mod_c.bin", mlp_mod, NUM_PATCHES, H);

    /* 11. FFN gate: gate = mlp_mod @ ffg_weight.T */
    uint8_t *fg_i8 = (uint8_t*)malloc((size_t)FD * H);
    float *fg_scale = (float*)malloc(FD * sizeof(float));
    load_i8(dir, "block_0_ffg.i8", fg_i8, (size_t)FD * H);
    load_f32(dir, "block_0_ffg.scale", fg_scale, FD);

    size_t fd_elems = (size_t)NUM_PATCHES * FD;
    float *gate = (float*)malloc(fd_elems * sizeof(float));
    for (int row = 0; row < NUM_PATCHES; row++)
        for (int col = 0; col < FD; col++) {
            float sum = 0;
            for (int kk = 0; kk < H; kk++)
                sum += mlp_mod[row * H + kk] * (float)(int8_t)fg_i8[col * H + kk];
            gate[row * FD + col] = sum;
        }
    free(fg_i8); free(fg_scale);

    /* 12. FFN up: up = mlp_mod @ ff1_weight.T */
    uint8_t *f1_i8 = (uint8_t*)malloc((size_t)FD * H);
    float *f1_scale = (float*)malloc(FD * sizeof(float));
    load_i8(dir, "block_0_ff1.i8", f1_i8, (size_t)FD * H);
    load_f32(dir, "block_0_ff1.scale", f1_scale, FD);

    float *up = (float*)malloc(fd_elems * sizeof(float));
    for (int row = 0; row < NUM_PATCHES; row++)
        for (int col = 0; col < FD; col++) {
            float sum = 0;
            for (int kk = 0; kk < H; kk++)
                sum += mlp_mod[row * H + kk] * (float)(int8_t)f1_i8[col * H + kk];
            up[row * FD + col] = sum;
        }
    free(f1_i8); free(f1_scale); free(mlp_mod);

    /* 13. SwiGLU: gate = SiLU(gate) * up */
    for (int i = 0; i < (int)fd_elems; i++) {
        float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
    free(up);

    /* 14. FFN down: ff_out = gate @ ff2_weight.T */
    uint8_t *f2_i8 = (uint8_t*)malloc((size_t)H * FD);
    float *f2_scale = (float*)malloc(H * sizeof(float));
    load_i8(dir, "block_0_ff2.i8", f2_i8, (size_t)H * FD);
    load_f32(dir, "block_0_ff2.scale", f2_scale, H);

    float *ff_out = (float*)malloc(x_elems * sizeof(float));
    for (int row = 0; row < NUM_PATCHES; row++)
        for (int col = 0; col < H; col++) {
            float sum = 0;
            for (int kk = 0; kk < FD; kk++)
                sum += gate[row * FD + kk] * (float)(int8_t)f2_i8[col * FD + kk];
            ff_out[row * H + col] = sum;
        }
    free(f2_i8); free(f2_scale); free(gate);
    printf("FF out: [0,0]=%.6f\n", ff_out[0]);
    save_bin("build/ref_bl0_ff_out_c.bin", ff_out, NUM_PATCHES, H);

    /* 15. Gated residual: x = x + gate_mlp * ff_out */
    for (int i = 0; i < (int)x_elems; i++)
        after_attn[i] = after_attn[i] + g_mlp[i % H] * ff_out[i];
    free(ff_out);
    printf("After MLP: [0,0]=%.6f\n", after_attn[0]);
    save_bin("build/ref_bl0_after_mlp_c.bin", after_attn, NUM_PATCHES, H);

    printf("\n=== Block-0 CPU Reference Complete ===\n");

    free(x); free(modulated); free(q); free(k); free(v);
    free(after_attn); free(params);
    return 0;
}
