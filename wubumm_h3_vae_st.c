/*
 * wubumm_h3_vae_st.c — C11 H3 Video VAE Decoder (safetensors direct load)
 * Loads ALL weights directly from the safetensors checkpoint using wubumm_st_* API.
 * No weight extraction to files — single-file load at startup.
 *
 * Architecture (Wan2GP reference):
 *   1. post_quant_conv: 1x1x1 conv [24, 24]
 *   2. x_embedder: Linear(24, 2048)
 *   3. Append register_tokens [4, 2048] + cls_token [1, 2048] (zeros)
 *   4. Compute 3D position IDs -> RoPE cos/sin
 *   5. 36x TransformerBlock (RMSNorm -> Attn(RoPE, QK norm) -> scale1 -> RMSNorm -> FFN(SwiGLU) -> scale2)
 *   6. LayerNorm -> Linear(2048, 3072) -> strip register+cls tokens
 *   7. Unpatchify: [3136, 3072] -> [7, 3, 512, 896]
 *
 * Build (MSVC): cl /O2 /std:c11 /openmp /Fe:build\h3_vae_st.exe src\wubumm_h3_vae_st.c src\wubumm_safetensors.c
 * Build (GCC):  gcc -O2 -std=c11 -fopenmp -I src -o build/h3_vae_st.exe src/wubumm_h3_vae_st.c src/wubumm_safetensors.c -lm
 * Usage: h3_vae_st.exe <safetensors> <latents_file> <output_raw> [num_blocks]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "wubumm_safetensors.h"
#include "wubumm_convrot.h"

/* Debug dumps were UNCONDITIONAL: every decode wrote dbg_q_before_rope/k_before_rope/
 * dbg_q_rope/dbg_k_rope/dbg_v/dbg_attn_out for block 0 - tens of megabytes of I/O and file
 * churn on every production run, with no way to turn it off. They are now behind H3_VAE_DEBUG=1.
 * The instrument has to be switchable off before you can trust a timing measurement. */
static int vae_debug = -1;
static int vae_debug_on(void) {
    if (vae_debug < 0) vae_debug = getenv("H3_VAE_DEBUG") ? 1 : 0;
    return vae_debug;
}

/* Shared core functions from vae_core.c */
extern void vae_matmul_tiled(float *out, const float *x, const float *w, int M, int N, int K);
extern void vae_linear_layer(float *out, const float *x, const float *w, const float *b, int M, int N, int K);
extern void vae_rmsnorm(float *out, const float *x, const float *w, int n);
extern void vae_layernorm(float *out, const float *x, const float *w, const float *b, int n);
extern void vae_compute_rope(float *cos_out, float *sin_out, int latent_t, int latent_h, int latent_w, int seq_full);
extern void vae_apply_rope_qk_norm(float *q, int seq, int heads, int head_dim, const float *cos, const float *sin, int rope_dim, float *work_buf);
extern void vae_attention_forward(float *out, const float *q, const float *k, const float *v, int seq, int heads, int head_dim);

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
#define VAE_ROPE_DIM 48  /* VAE_HEAD_DIM * 0.75 */

/* ---- Math helpers ---- */
static float silu(float x) {
    return x / (1.0f + expf(-x));
}


/* ---- VAE Decoder ---- */
typedef struct {
    /* Safetensors handle */
    wubumm_st_t *st;

    /* Weights (all loaded from safetensors, FP16->F32 converted) */
    float *x_embed_w, *x_embed_b;
    float *norm_out_w, *norm_out_b;
    float *proj_out_w, *proj_out_b;
    float *reg_tokens;
    float *mask_token;

    float *bn1[VAE_BLOCKS], *bn2[VAE_BLOCKS];
    float *bqkv_w[VAE_BLOCKS], *bqkv_b[VAE_BLOCKS];
    float *bout_w[VAE_BLOCKS], *bout_b[VAE_BLOCKS];
    float *bw1_w[VAE_BLOCKS], *bw1_b[VAE_BLOCKS];
    float *bw2_w[VAE_BLOCKS], *bw2_b[VAE_BLOCKS];
    float *scale1[VAE_BLOCKS], *scale2[VAE_BLOCKS];

    /* Normalization params (FP32, not used in decode path) */
    float latents_mean[VAE_LATENT], latents_std[VAE_LATENT];
    float post_quant_w[VAE_LATENT * VAE_LATENT], post_quant_b[VAE_LATENT];

    /* Buffers */
    float *x, *norm1, *norm2, *qkv, *attn_out, *ff1, *ff2, *tmp;
    float *q_buf, *k_buf;
    int seq;
    int convrot;   /* INT8 linears are ConvRot (Hadamard-rotated) weights */
} VAE;

static int st_raw_i8(wubumm_st_t *st, const st_tensor_info_t *ti, int8_t *dst, int64_t count) {
    if (!st || !ti || !dst || ti->dtype != ST_DTYPE_I8) return -1;
    if (ti->size < count) return -2;
    memcpy(dst, (const int8_t *)(st->data + st->data_offset + ti->offset), (size_t)count);
    return 0;
}

static int vae_load_auto(wubumm_st_t *st, const char *name, float *dst, int64_t count) {
    const st_tensor_info_t *ti = wubumm_st_find(st, name);
    if (!ti) { fprintf(stderr, "  tensor missing: %s\n", name); return -1; }
    if (ti->dtype == ST_DTYPE_F32) return wubumm_st_get_f32_direct(st, name, dst, count);
    if (ti->dtype == ST_DTYPE_F16) return wubumm_st_get_f16_as_f32(st, name, dst, count);
    if (ti->dtype == ST_DTYPE_BF16) return wubumm_st_get_bf16_as_f32(st, name, dst, count);
    if (ti->dtype == ST_DTYPE_I8) {
        char sname[256];
        snprintf(sname, sizeof(sname), "%s_scale", name);
        const st_tensor_info_t *si = wubumm_st_find(st, sname);
        if (!si) { fprintf(stderr, "  scale missing: %s\n", sname); return -2; }
        int64_t rows = si->shape[0];
        if (rows <= 0 || count % rows) return -3;
        float *sc = malloc((size_t)rows * sizeof(float));
        int rc = wubumm_st_get_f32_direct(st, sname, sc, rows);
        if (rc) { free(sc); return rc; }
        int8_t *raw = malloc((size_t)count);
        rc = st_raw_i8(st, ti, raw, count);
        if (rc) { free(sc); free(raw); return rc; }
        int64_t cols = count / rows;
        for (int64_t r = 0; r < rows; r++)
            for (int64_t c = 0; c < cols; c++)
                dst[r*cols+c] = (float)raw[r*cols+c] * sc[r];
        free(sc); free(raw);
        return 0;
    }
    return -4;
}

static int vae_load(VAE *v, const char *safetensors_path) {
    fprintf(stderr, "VAE: opening safetensors %s...\n", safetensors_path);
    fflush(stderr);

    v->st = wubumm_st_open(safetensors_path);
    if (!v->st) {
        fprintf(stderr, "  FAILED to open safetensors\n");
        return -1;
    }
    fprintf(stderr, "  opened OK, %d tensors\n", v->st->num_tensors);
    fflush(stderr);

    /* Comfy-Org INT8 repacks store ConvRot (Hadamard-rotated) linear weights.
     * The activation of every quantized linear must be rotated by H(256)
     * before the GEMM, or the layer computes a different linear map. */
    v->convrot = wubumm_st_find(v->st, "decoder.transformer_blocks.0.attn.to_qkv.comfy_quant") ? 1 : 0;
    fprintf(stderr, "  convrot INT8 linears: %s\n", v->convrot ? "YES (Hadamard-256 rotation on activations)" : "no");
    fflush(stderr);

    /* Allocate and load weights */
    v->x_embed_w = malloc(VAE_HIDDEN * VAE_LATENT * sizeof(float));
    v->x_embed_b = malloc(VAE_HIDDEN * sizeof(float));
    v->norm_out_w = malloc(VAE_HIDDEN * sizeof(float));
    v->norm_out_b = malloc(VAE_HIDDEN * sizeof(float));
    v->proj_out_w = malloc(VAE_OUT * VAE_HIDDEN * sizeof(float));
    v->proj_out_b = malloc(VAE_OUT * sizeof(float));
    v->reg_tokens = malloc(VAE_REG_TOK * VAE_HIDDEN * sizeof(float));
    v->mask_token = malloc(VAE_CLS_TOK * VAE_HIDDEN * sizeof(float));

    #define LOAD_AUTO(name, dst, cnt) do { \
        int rc = vae_load_auto(v->st, name, dst, (int64_t)(cnt)); \
        if (rc != 0) { fprintf(stderr, "  FAILED to load '%s' (rc=%d)\n", name, rc); return -1; } \
    } while(0)

    /* F32/F16/BF16/I8+scale all resolve through one owner: the fp16 release of the video VAE stores
     * latents_mean/std as F16, so a strict F32 loader refused a perfectly good checkpoint. */
    #define LOAD_F32(name, dst, cnt) do { \
        int rc = vae_load_auto(v->st, name, dst, (int64_t)(cnt)); \
        if (rc != 0) { fprintf(stderr, "  FAILED to load '%s' (rc=%d)\n", name, rc); return -1; } \
    } while(0)

    LOAD_AUTO("decoder.x_embedder.weight", v->x_embed_w, VAE_HIDDEN * VAE_LATENT);
    LOAD_AUTO("decoder.x_embedder.bias", v->x_embed_b, VAE_HIDDEN);
    LOAD_AUTO("decoder.norm_out.weight", v->norm_out_w, VAE_HIDDEN);
    LOAD_AUTO("decoder.norm_out.bias", v->norm_out_b, VAE_HIDDEN);
    LOAD_AUTO("decoder.proj_out.weight", v->proj_out_w, VAE_OUT * VAE_HIDDEN);
    LOAD_AUTO("decoder.proj_out.bias", v->proj_out_b, VAE_OUT);
    LOAD_AUTO("decoder.register_tokens", v->reg_tokens, VAE_REG_TOK * VAE_HIDDEN);
    LOAD_AUTO("decoder.mask_token", v->mask_token, VAE_CLS_TOK * VAE_HIDDEN);

    /* post_quant_conv: shape [24, 24, 1, 1, 1] — we need [24, 24] (last 2 dims are 1x1x1) */
    {
        float *pq_tmp = malloc(24 * 24 * 1 * 1 * 1 * sizeof(float));
        LOAD_AUTO("post_quant_conv.weight", pq_tmp, 24 * 24);
        /* Copy first 24*24 elements (the rest are 1x1x1 = 1 element each) */
        memcpy(v->post_quant_w, pq_tmp, 24 * 24 * sizeof(float));
        free(pq_tmp);
    }
    LOAD_AUTO("post_quant_conv.bias", v->post_quant_b, VAE_LATENT);

    /* latents_mean/std are FP32 — not used in decode path but loaded for completeness */
    LOAD_F32("latents_mean", v->latents_mean, VAE_LATENT);
    LOAD_F32("latents_std", v->latents_std, VAE_LATENT);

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
        LOAD_AUTO(name, v->bn1[i], VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.norm2.weight", i);
        LOAD_AUTO(name, v->bn2[i], VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.attn.to_qkv.weight", i);
        LOAD_AUTO(name, v->bqkv_w[i], 3 * VAE_HIDDEN * VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.attn.to_qkv.bias", i);
        LOAD_AUTO(name, v->bqkv_b[i], 3 * VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.attn.to_out.weight", i);
        LOAD_AUTO(name, v->bout_w[i], VAE_HIDDEN * VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.attn.to_out.bias", i);
        LOAD_AUTO(name, v->bout_b[i], VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.ff.w1.weight", i);
        LOAD_AUTO(name, v->bw1_w[i], VAE_FF_OUT * VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.ff.w1.bias", i);
        LOAD_AUTO(name, v->bw1_b[i], VAE_FF_OUT);
        snprintf(name, 256, "decoder.transformer_blocks.%d.ff.w2.weight", i);
        LOAD_AUTO(name, v->bw2_w[i], VAE_HIDDEN * VAE_FF_HID);
        snprintf(name, 256, "decoder.transformer_blocks.%d.ff.w2.bias", i);
        LOAD_AUTO(name, v->bw2_b[i], VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.scale1", i);
        LOAD_AUTO(name, v->scale1[i], VAE_HIDDEN);
        snprintf(name, 256, "decoder.transformer_blocks.%d.scale2", i);
        LOAD_AUTO(name, v->scale2[i], VAE_HIDDEN);

        if (i % 6 == 0) {
            fprintf(stderr, "  loaded block %d/%d\n", i, VAE_BLOCKS);
            fflush(stderr);
        }
    }

    fprintf(stderr, "VAE: weights loaded OK\n");
    return 0;

    #undef LOAD_F16
    #undef LOAD_F32
}

static void vae_free(VAE *v) {
    free(v->x_embed_w); free(v->x_embed_b);
    free(v->norm_out_w); free(v->norm_out_b);
    free(v->proj_out_w); free(v->proj_out_b);
    free(v->reg_tokens); free(v->mask_token);
    for (int i = 0; i < VAE_BLOCKS; i++) {
        free(v->bn1[i]); free(v->bn2[i]);
        free(v->bqkv_w[i]); free(v->bqkv_b[i]);
        free(v->bout_w[i]); free(v->bout_b[i]);
        free(v->bw1_w[i]); free(v->bw1_b[i]);
        free(v->bw2_w[i]); free(v->bw2_b[i]);
        free(v->scale1[i]); free(v->scale2[i]);
    }
    free(v->x); free(v->norm1); free(v->norm2); free(v->qkv);
    free(v->attn_out); free(v->ff1); free(v->ff2); free(v->tmp);
    free(v->q_buf); free(v->k_buf);
    if (v->st) wubumm_st_close(v->st);
}

/* ---- VAE Decoder block ---- */
static void vae_decode_block(VAE *v, int blk, float *x, int seq,
                             const float *rope_cos, const float *rope_sin) {
    float *n1 = v->norm1, *n2 = v->norm2, *qkv_buf = v->qkv, *ao = v->attn_out;
    float *f1 = v->ff1, *f2 = v->ff2, *tmp = v->tmp;
    float *q_buf = v->q_buf, *k_buf = v->k_buf;

    int H = VAE_HEADS, D = VAE_HEAD_DIM;

    /* RMSNorm 1 */
    for (int s = 0; s < seq; s++)
        vae_rmsnorm(n1 + s * VAE_HIDDEN, x + s * VAE_HIDDEN, v->bn1[blk], VAE_HIDDEN);

    /* ConvRot: qkv_proj weights are stored Hadamard-rotated along the input
     * dim, so rotate the activation per 256-group before the GEMM. */
    if (v->convrot) wubumm_convrot_rotate(n1, (int64_t)seq * VAE_HIDDEN);

    /* QKV projection */
    vae_linear_layer(qkv_buf, n1, v->bqkv_w[blk], v->bqkv_b[blk], seq, 3 * VAE_HIDDEN, VAE_HIDDEN);

    /* Deinterleave Q, K, V */
    size_t HD = (size_t)H * D;
    float *v_layout = (float*)malloc(seq * HD * sizeof(float));
    for (int s = 0; s < seq; s++) {
        const float *src = qkv_buf + s * 3 * VAE_HIDDEN;
        for (int h = 0; h < H; h++) {
            for (int d = 0; d < D; d++)
                q_buf[s * HD + h * D + d] = src[h * 3 * D + d];
            for (int d = 0; d < D; d++)
                k_buf[s * HD + h * D + d] = src[h * 3 * D + D + d];
        }
        float *vdst = v_layout + s * HD;
        for (int h = 0; h < H; h++)
            for (int d = 0; d < D; d++)
                vdst[h * D + d] = src[h * 3 * D + 2 * D + d];
    }

    /* Debug: dump Q, K BEFORE RoPE (after deinterleave) for block 0 */
    if (blk == 0 && vae_debug_on()) {
        FILE *dbg = fopen("build/dbg_q_before_rope.bin", "wb");
        if (dbg) {
            int dims[2] = {seq, HD};
            fwrite(dims, sizeof(int), 2, dbg);
            fwrite(q_buf, sizeof(float), seq * HD, dbg);
            fclose(dbg);
            fprintf(stderr, "    saved build/dbg_q_before_rope.bin\n");
        }
        dbg = fopen("build/dbg_k_before_rope.bin", "wb");
        if (dbg) {
            int dims[2] = {seq, HD};
            fwrite(dims, sizeof(int), 2, dbg);
            fwrite(k_buf, sizeof(float), seq * HD, dbg);
            fclose(dbg);
            fprintf(stderr, "    saved build/dbg_k_before_rope.bin\n");
        }
    }

    /* Apply RoPE + QK norm (shared function) */
    float *rope_work = (float*)malloc(seq * HD * sizeof(float));
    vae_apply_rope_qk_norm(q_buf, seq, H, D, rope_cos, rope_sin, VAE_ROPE_DIM, rope_work);
    vae_apply_rope_qk_norm(k_buf, seq, H, D, rope_cos, rope_sin, VAE_ROPE_DIM, rope_work);
    free(rope_work);

    /* Debug: dump Q, K after RoPE for block 0 */
    if (blk == 0 && vae_debug_on()) {
        FILE *dbg = fopen("build/dbg_q_rope.bin", "wb");
        if (dbg) {
            int dims[2] = {seq, HD};
            fwrite(dims, sizeof(int), 2, dbg);
            fwrite(q_buf, sizeof(float), seq * HD, dbg);
            fclose(dbg);
            fprintf(stderr, "    saved build/dbg_q_rope.bin\n");
        }
        dbg = fopen("build/dbg_k_rope.bin", "wb");
        if (dbg) {
            int dims[2] = {seq, HD};
            fwrite(dims, sizeof(int), 2, dbg);
            fwrite(k_buf, sizeof(float), seq * HD, dbg);
            fclose(dbg);
            fprintf(stderr, "    saved build/dbg_k_rope.bin\n");
        }
        dbg = fopen("build/dbg_v.bin", "wb");
        if (dbg) {
            int dims[2] = {seq, HD};
            fwrite(dims, sizeof(int), 2, dbg);
            fwrite(v_layout, sizeof(float), seq * HD, dbg);
            fclose(dbg);
            fprintf(stderr, "    saved build/dbg_v.bin\n");
        }
    }

    /* Combined softmax attention (shared function) */
    vae_attention_forward(ao, q_buf, k_buf, v_layout, seq, H, D);

    /* Debug: dump attention output for block 0 */
    if (blk == 0 && vae_debug_on()) {
        FILE *dbg = fopen("build/dbg_attn_out.bin", "wb");
        if (dbg) {
            int dims[2] = {seq, HD};
            fwrite(dims, sizeof(int), 2, dbg);
            fwrite(ao, sizeof(float), seq * HD, dbg);
            fclose(dbg);
            fprintf(stderr, "    saved build/dbg_attn_out.bin\n");
        }
    }

    free(v_layout);

    /* Output proj + residual (with scale1) */
    if (v->convrot) wubumm_convrot_rotate(ao, (int64_t)seq * VAE_HIDDEN);
    vae_linear_layer(tmp, ao, v->bout_w[blk], v->bout_b[blk], seq, VAE_HIDDEN, VAE_HIDDEN);
    for (int i = 0; i < seq * VAE_HIDDEN; i++) x[i] += tmp[i] * v->scale1[blk][i % VAE_HIDDEN];

    /* RMSNorm 2 */
    for (int s = 0; s < seq; s++)
        vae_rmsnorm(n2 + s * VAE_HIDDEN, x + s * VAE_HIDDEN, v->bn2[blk], VAE_HIDDEN);
    if (v->convrot) wubumm_convrot_rotate(n2, (int64_t)seq * VAE_HIDDEN);

    /* FFN: SwiGLU with SiLU. f1 is row-major [seq, 2*inner]: per token the
     * first half is the gate, the second half the up projection. */
    vae_linear_layer(f1, n2, v->bw1_w[blk], v->bw1_b[blk], seq, VAE_FF_OUT, VAE_HIDDEN);
    for (int s = 0; s < seq; s++) {
        const float *g = f1 + (size_t)s * VAE_FF_OUT;
        const float *u = g + VAE_FF_HID;
        float *o = f2 + (size_t)s * VAE_FF_HID;
        for (int j = 0; j < VAE_FF_HID; j++) o[j] = silu(g[j]) * u[j];
    }

    /* Down proj + residual (with scale2) */
    if (v->convrot) wubumm_convrot_rotate(f2, (int64_t)seq * VAE_FF_HID);
    vae_linear_layer(tmp, f2, v->bw2_w[blk], v->bw2_b[blk], seq, VAE_HIDDEN, VAE_FF_HID);
    for (int i = 0; i < seq * VAE_HIDDEN; i++) x[i] += tmp[i] * v->scale2[blk][i % VAE_HIDDEN];
}



/* Callable entry so the release executable can BE the C11 decoder instead of shelling out to
 * PyTorch. The standalone binary keeps a main() behind H3_VAE_ST_STANDALONE; the unified
 * vae_decode.exe links this file and calls it directly. */

/* ---------------------------------------------------------------------------------------------
 * LATENT DENORMALISATION - the plumbing stage that was missing entirely.
 *
 * ComfyUI's MiniMaxH3VideoVAE.decode() opens with:
 *     # z: [B, 24, T_lat, H_lat, W_lat] normalized latents -> float32 pixels [B, 3, T, H, W] in [0, 1]
 *     latents_mean = self.latents_mean.view(1, -1, 1, 1, 1).to(z)
 *     latents_std  = self.latents_std.view(1, -1, 1, 1, 1).to(z)
 *     z = z * latents_std + latents_mean
 * so the DiT's latents are NORMALISED and the VAE must undo that before post_quant_conv.
 *
 * This decoder fed the raw latents straight into post_quant_conv, and tools/vae_decode_pytorch.py -
 * the hand-written replica used as the "PyTorch reference" - made the same omission. The two therefore
 * agreed at cos 1.000000000 while both decoded the wrong input, and the visible symptom was a final
 * frame cosine of only 0.93 against ComfyUI. Agreement with a replica is not agreement with the
 * reference. These are ComfyUI's LATENTS_MEAN / LATENTS_STD, verbatim.
 * ------------------------------------------------------------------------------------------- */
static const float H3_LATENTS_MEAN[24] = {
    0.858090341f, -0.960659146f, 1.066164017f, -0.509032547f, -0.272758186f, -1.367541432f,
    -0.255325496f, -0.269075543f, -0.537684083f, -0.046409730f, 0.665737033f, 0.196901277f,
    -0.546060801f, -0.403534204f, -0.236830249f, 0.259284526f, -0.301339447f, 0.211341992f,
    -1.120684862f, 0.358193338f, -0.042251438f, 0.260482997f, 0.228640929f, 0.705603182f,
};
static const float H3_LATENTS_STD[24] = {
    1.222377419f, 1.276726365f, 1.683177471f, 1.754945517f, 1.563621640f, 2.194143534f,
    0.965313792f, 1.056988597f, 0.841948926f, 0.772995293f, 1.895593762f, 0.946841836f,
    0.799680948f, 0.449889004f, 0.719739974f, 0.693629324f, 2.961095095f, 2.769419909f,
    3.049618483f, 2.108805418f, 3.276226282f, 3.162735701f, 2.281681299f, 2.612784386f,
};

/* z must be denormalised once, on the input, before post_quant_conv. */
static void h3_denormalise_latents(float *z, int seq, int ch, int enable) {
    if (!enable || ch != 24) return;
    int s;    /* declared outside: MSVC OpenMP 2.0 loop form */
    #pragma omp parallel for schedule(static)
    for (s = 0; s < seq; s++) {
        float *row = z + (size_t)s * ch;
        for (int c = 0; c < ch; c++)
            row[c] = row[c] * H3_LATENTS_STD[c] + H3_LATENTS_MEAN[c];
    }
}

int h3_vae_decode_st(int argc, char **argv) {
    fprintf(stderr, "VAE-ST: starting, argc=%d\n", argc);
    fflush(stderr);
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <safetensors> <latents_file> <output_raw> [num_blocks]\n", argv[0]);
        fprintf(stderr, "  latents_file: raw f32 binary with 8-byte header (rows, cols)\n");
        fprintf(stderr, "  output_raw: raw f32 binary with 8-byte header (rows, cols)\n");
        fprintf(stderr, "  num_blocks: number of transformer blocks to run (1-36, default=1 for test)\n");
        return 1;
    }

    const char *safetensors_path = argv[1];
    const char *latents_file = argv[2];
    const char *output_file = argv[3];
    int num_blocks = 1;  /* default: 1 block for testing */
    if (argc > 4) num_blocks = atoi(argv[4]);
    if (num_blocks > VAE_BLOCKS) num_blocks = VAE_BLOCKS;
    if (num_blocks < 1) num_blocks = 1;

    /* Load VAE */
    VAE *v = calloc(1, sizeof(VAE));
    if (vae_load(v, safetensors_path) != 0) return 1;

    /* Load latents [seq, channels] from raw f32 binary with 8-byte header */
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

    /* Undo the DiT's latent normalisation (ComfyUI decode() line 702). On by default:
     * H3_VAE_NO_DENORM=1 exists only to reproduce the old, wrong decoding for comparison. */
    {
        int denorm = getenv("H3_VAE_NO_DENORM") ? 0 : 1;
        h3_denormalise_latents(latents, seq_lat, latent_ch, denorm);
        fprintf(stderr, "VAE: latent denormalisation %s (z = z*LATENTS_STD + LATENTS_MEAN)\n",
                denorm ? "ON" : "OFF (H3_VAE_NO_DENORM)");
    }

    /* Apply post_quant_conv (1x1x1 conv on channel dim) */
    /* post_quant_w is [24, 24], post_quant_b is [24] */
    float *latents_pq = malloc(seq_lat * VAE_LATENT * sizeof(float));
    int s;
    #pragma omp parallel for schedule(static)
    for (s = 0; s < seq_lat; s++) {
        for (int c = 0; c < VAE_LATENT; c++) {
            float sum = v->post_quant_b[c];
            for (int k = 0; k < VAE_LATENT; k++)
                sum += latents[s * VAE_LATENT + k] * v->post_quant_w[c * VAE_LATENT + k];
            latents_pq[s * VAE_LATENT + c] = sum;
        }
    }
    fprintf(stderr, "  After post_quant_conv: [%.4f, %.4f]\n",
            latents_pq[0], latents_pq[seq_lat * VAE_LATENT - 1]);
    fflush(stderr);
    /* Save for comparison */
    {
        FILE *dbg = fopen("build/post_quant_c.bin", "wb");
        if (dbg) {
            int dims[2] = {seq_lat, VAE_LATENT};
            fwrite(dims, sizeof(int), 2, dbg);
            fwrite(latents_pq, sizeof(float), seq_lat * VAE_LATENT, dbg);
            fclose(dbg);
            fprintf(stderr, "    saved build/post_quant_c.bin\n");
        }
    }
    fflush(stderr);

    /* Compute 3D position IDs and RoPE */
    /* Latent shape: [1, 24, 7, 16, 28] -> T=7, H=16, W=28 */
    int latent_t = 7, latent_h = 16, latent_w = 28;
    int num_patches = latent_t * latent_h * latent_w;  /* 3136 */
    int seq_full = num_patches + VAE_SUFFIX;  /* 3141 */

    float *rope_cos = malloc(seq_full * VAE_ROPE_DIM * sizeof(float));
    float *rope_sin = malloc(seq_full * VAE_ROPE_DIM * sizeof(float));
    vae_compute_rope(rope_cos, rope_sin, latent_t, latent_h, latent_w, seq_full);

    /* Allocate buffers for full sequence (latents + register + cls) */
    v->seq = seq_full;
    v->x = malloc(seq_full * VAE_HIDDEN * sizeof(float));
    v->norm1 = malloc(seq_full * VAE_HIDDEN * sizeof(float));
    v->norm2 = malloc(seq_full * VAE_HIDDEN * sizeof(float));
    v->qkv = malloc(seq_full * 3 * VAE_HIDDEN * sizeof(float));
    v->attn_out = malloc(seq_full * VAE_HIDDEN * sizeof(float));
    v->ff1 = malloc(seq_full * VAE_FF_OUT * sizeof(float));
    v->ff2 = malloc(seq_full * VAE_FF_HID * sizeof(float));
    v->tmp = malloc(seq_full * VAE_HIDDEN * sizeof(float));
    v->q_buf = malloc(seq_full * VAE_HEADS * VAE_HEAD_DIM * sizeof(float));
    v->k_buf = malloc(seq_full * VAE_HEADS * VAE_HEAD_DIM * sizeof(float));

    /* Project latents to hidden dim -> tokens [0..num_patches-1] */
    vae_linear_layer(v->x, latents_pq, v->x_embed_w, v->x_embed_b, num_patches, VAE_HIDDEN, VAE_LATENT);

    /* Append register tokens -> tokens [num_patches..num_patches+3] */
    memcpy(v->x + num_patches * VAE_HIDDEN, v->reg_tokens, VAE_REG_TOK * VAE_HIDDEN * sizeof(float));

    /* Append cls token (zeros) -> token [num_patches+4] */
    memset(v->x + (num_patches + VAE_REG_TOK) * VAE_HIDDEN, 0, VAE_CLS_TOK * VAE_HIDDEN * sizeof(float));

    free(latents);
    free(latents_pq);

    /* Debug: check x_embedder output */
    {
        float xmin = 1e30f, xmax = -1e30f;
        for (int i = 0; i < seq_full * VAE_HIDDEN; i++) {
            if (v->x[i] < xmin) xmin = v->x[i];
            if (v->x[i] > xmax) xmax = v->x[i];
        }
        fprintf(stderr, "    x_embed range: [%.6f, %.6f]\n", xmin, xmax);
        fflush(stderr);
        /* Save x_embed for comparison */
        FILE *dbg = fopen("build/x_embed_c.bin", "wb");
        if (dbg) {
            int dims[2] = {seq_full, VAE_HIDDEN};
            fwrite(dims, sizeof(int), 2, dbg);
            fwrite(v->x, sizeof(float), seq_full * VAE_HIDDEN, dbg);
            fclose(dbg);
            fprintf(stderr, "    saved build/x_embed_c.bin\n");
        }
    }

    /* Run transformer blocks */
    fprintf(stderr, "  Running %d blocks (of %d total)...\n", num_blocks, VAE_BLOCKS);
    fflush(stderr);

    for (int bl = 0; bl < num_blocks; bl++) {
        vae_decode_block(v, bl, v->x, seq_full, rope_cos, rope_sin);
        fprintf(stderr, "  VAE block %d/%d done\n", bl+1, VAE_BLOCKS);
        fflush(stderr);
        /* Debug: save hidden state after each block */
        if (bl == 0 || bl == 1 || bl == 35) {
            char dbgname[256];
            snprintf(dbgname, 256, "build/h_block_%d_c.bin", bl);
            FILE *dbg = fopen(dbgname, "wb");
            if (dbg) {
                int dims[2] = {seq_full, VAE_HIDDEN};
                fwrite(dims, sizeof(int), 2, dbg);
                fwrite(v->x, sizeof(float), seq_full * VAE_HIDDEN, dbg);
                fclose(dbg);
                fprintf(stderr, "    saved %s\n", dbgname);
            }
        }
    }

    /* LayerNorm (norm_out with weight + bias) */
    for (s = 0; s < seq_full; s++)
        vae_layernorm(v->norm1 + s * VAE_HIDDEN, v->x + s * VAE_HIDDEN, v->norm_out_w, v->norm_out_b, VAE_HIDDEN);

    /* proj_out: [seq_full, VAE_HIDDEN] -> [seq_full, VAE_OUT] */
    float *output_full = malloc(seq_full * VAE_OUT * sizeof(float));
    vae_linear_layer(output_full, v->norm1, v->proj_out_w, v->proj_out_b, seq_full, VAE_OUT, VAE_HIDDEN);

    /* Strip register+cls tokens: take only [0..num_patches-1] */
    /* Write output as [num_patches, VAE_OUT] raw f32 with 8-byte header */
    FILE *out = fopen(output_file, "wb");
    if (!out) { fprintf(stderr, "Cannot open %s\n", output_file); return 1; }
    int out_dims[2] = {num_patches, VAE_OUT};
    fwrite(out_dims, sizeof(int), 2, out);
    fwrite(output_full, sizeof(float), num_patches * VAE_OUT, out);
    fclose(out);

    fprintf(stderr, "VAE: output saved to %s [%d, %d]\n", output_file, num_patches, VAE_OUT);

    /* Debug: check output range */
    {
        float omin = 1e30f, omax = -1e30f, omean = 0;
        for (int i = 0; i < num_patches * VAE_OUT; i++) {
            if (output_full[i] < omin) omin = output_full[i];
            if (output_full[i] > omax) omax = output_full[i];
            omean += output_full[i];
        }
        omean /= (num_patches * VAE_OUT);
        fprintf(stderr, "    output range: [%.6f, %.6f] mean=%.6f\n", omin, omax, omean);
    }

    /* Cleanup */
    free(output_full);
    free(rope_cos); free(rope_sin);
    vae_free(v);
    free(v);
    return 0;
}

#ifdef H3_VAE_ST_STANDALONE
int main(int argc, char **argv) { return h3_vae_decode_st(argc, argv); }
#endif
