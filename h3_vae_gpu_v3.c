/*
 * h3_vae_gpu_v3.c — Fully GPU-resident H3 VAE Decoder
 * ALL compute on GPU — zero CPU sync points during block loop.
 *
 * Shaders:
 *   20: GEMM_SIMPLE  21: SwiGLU     13: ADD_BIAS
 *   33: VAE_ATTN_GPU 35: RMSNORM3   36: SCALE_RESIDUAL
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <Windows.h>
#include "wubumm_vk2.h"
#include "wubumm_safetensors.h"
#include "h3vk2_wload.h"
#include "wubumm_vae_temporal.h"
#include "wubumm_vae_tiles.h"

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
#define VAE_ROPE_DIM 48

/* Shader ids are resolved BY NAME at startup. Numeric ids are an index into the registration
 * order in wubumm_vk2_create(), and by the time this decoder ran, 35 was the H3 VAE attention and
 * 36 was the 7-buffer SLA attention -- so the rmsnorm and residual dispatches were rejected and
 * the decoder fell back to whatever the buffers already held. */
static int g_sh_gemm_simple = -1, g_sh_gemm_tiled = -1, g_sh_swiglu = -1, g_sh_add_bias = -1;
static int g_sh_vae_attn = -1, g_sh_rmsnorm3 = -1, g_sh_scale_resid = -1, g_sh_qkv_post = -1,
           g_sh_repack = -1, g_sh_transpose_k = -1, g_sh_softmax_rows = -1, g_sh_gemm = -1,
           g_sh_gemm_f16 = -1, g_sh_cast = -1;
static int g_sh_trk_f16 = -1;   /* resolved lazily by name in h3_attn_gemm_block */
/* Coopmat attention staging (allocated in main when H3_VAE_CMAT): Q chunk f16, K/V padded
   f16 (reused per head), V^T padded f16, probs cast f16. */
static wubumm_vk_buf_t *g_attn_qh16, *g_attn_kvh16, *g_attn_vth16, *g_attn_ph16;

/* gemm_tiled's workgroup grid is (ceil(N/64), ceil(M/64)) -- a 2D tiling convention. The naive
 * kernel took a flat (M,N,1) grid, so swapping the kernel without swapping the grid made a block
 * cost 444 s instead of 17 s. p = {M, N, K, 0, 0, 0}. */
/* f32 -> IEEE half packing, so weights can be uploaded at half size (the checkpoint is fp16 already). */
static void pack_half(const float *src, size_t n, unsigned short *dst) {
    for (size_t i = 0; i < n; i++) {
        unsigned x; memcpy(&x, &src[i], 4);
        unsigned sign = (x >> 16) & 0x8000u;
        int exp = (int)((x >> 23) & 0xffu) - 127 + 15;
        unsigned mant = x & 0x7fffffu;
        unsigned short h = (exp <= 0) ? (unsigned short)sign
                         : (exp >= 31) ? (unsigned short)(sign | 0x7c00u)
                         : (unsigned short)(sign | ((unsigned)exp << 10) | (mant >> 13));
        dst[i] = h;
    }
}

static void vae_gemm(wubumm_vk_ctx_t *vk, wubumm_vk_buf_t **b, const uint32_t *p) {
    wubumm_vk_dispatch(vk, g_sh_gemm_tiled, b, 3, p, 6,
                       (p[1] + 63) / 64, (p[0] + 63) / 64, 1);
}

static int vae_resolve_shaders(wubumm_vk_ctx_t *vk) {
    struct { const char *name; int *slot; int want_bufs; } tbl[] = {
        {"gemm_simple_shader",            &g_sh_gemm_simple,  3},
        {"gemm_tiled_shader",             &g_sh_gemm_tiled,   3},
        {"swiglu_shader",                 &g_sh_swiglu,       3},
        {"add_bias_shader",               &g_sh_add_bias,     3},
        {"h3_vae_attention_gpu_shader",   &g_sh_vae_attn,     4},
        {"h3_rmsnorm3_shader",            &g_sh_rmsnorm3,     3},
        {"h3_residual_shader",            &g_sh_scale_resid,  3},
        {"h3_vae_qkv_post_shader",        &g_sh_qkv_post,     6},
        {"h3_vae_repack_shader",          &g_sh_repack,       2},
        {"h3_vae_transpose_k_shader",     &g_sh_transpose_k,  2},
        {"h3_vae_softmax_rows_shader",    &g_sh_softmax_rows, 2},
        {"gemm_tiled_shader",             &g_sh_gemm,         3},
        {"gemm_tiled_f16_shader",         &g_sh_gemm_f16,     3},
        {"h3_cast_f16_shader",            &g_sh_cast,         2},
    };
    int bad = 0;
    for (size_t i = 0; i < sizeof tbl / sizeof tbl[0]; i++) {
        int id = wubumm_vk_shader_id(vk, tbl[i].name);
        if (id < 0) { fprintf(stderr, "SHADER %s NOT REGISTERED\n", tbl[i].name); bad = 1; continue; }
        uint32_t nb = wubumm_vk_shader_buffers(vk, id);
        fprintf(stderr, "SHADER %-32s id=%2d bufs=%u want=%d %s\n", tbl[i].name, id, nb, tbl[i].want_bufs, nb == (uint32_t)tbl[i].want_bufs ? "OK" : "MISMATCH");
        if (nb != (uint32_t)tbl[i].want_bufs) { bad = 1; continue; }
        *tbl[i].slot = id;
    }
    if (bad) { fprintf(stderr, "FATAL: VAE shader contract broken\n"); return -1; }
    return 0;
}

/* gemm_simple is the naive kernel: ~31 GFLOPS on this box, which is what made a VAE block
 * cost 17 s. gemm_tiled has the same contract (3 buffers, push{6}) and is the tiled path. */
#define SHADER_GEMM_SIMPLE    (g_sh_gemm_tiled)  /* resolved by name; grid via vae_gemm */
#define SHADER_SWIGLU         (g_sh_swiglu)
#define SHADER_ADD_BIAS       (g_sh_add_bias)
#define SHADER_VAE_ATTN_GPU   (g_sh_vae_attn)
#define SHADER_RMSNORM3       (g_sh_rmsnorm3)
#define SHADER_SCALE_RESIDUAL (g_sh_scale_resid)
#define SHADER_QKV_POST       (g_sh_qkv_post)

static void compute_rope(float *cos_out, float *sin_out,
                         int lt, int lh, int lw, int seq_full) {
    /* Coords computed inline from the loop indices below: a fixed [64] coord table silently
       corrupted every token with w >= 64 (720p latent W=78) while 480p (W=28) stayed clean. */
    int np = lt*lh*lw;
    float invf[8];
    /* freq[k] = 100^(-2k/16), NOT /48: the reference builds eight pairs PER AXIS over a 16-dim base.
     * Verified against the reference table: max |angle difference| fell from 2.75 rad to ~1e-7 with
     * this single change (coord = 2*(i+0.5)/dim - 1 was already right). */
    for (int i = 0; i < 8; i++) invf[i] = 1.0f/powf(100.0f, 2.0f*i/16.0f);
    int idx = 0;
    for (int t = 0; t < lt; t++) for (int h = 0; h < lh; h++) for (int w = 0; w < lw; w++) {
        float pos[3] = { 2.0f*(t+0.5f)/lt - 1.0f, 2.0f*(h+0.5f)/lh - 1.0f, 2.0f*(w+0.5f)/lw - 1.0f };
        float ang[48];
        for (int a = 0; a < 3; a++) for (int f = 0; f < 8; f++)
            ang[a*8+f] = 2.0f*3.14159265f*pos[a]*invf[f];
        for (int f = 0; f < 24; f++) ang[24+f] = ang[f];
        for (int d = 0; d < 48; d++) {
            cos_out[idx*48+d] = cosf(ang[d]);
            sin_out[idx*48+d] = sinf(ang[d]);
        }
        idx++;
    }
    for (int s = np; s < seq_full; s++) for (int d = 0; d < 48; d++) {
        cos_out[s*48+d] = 1.0f; sin_out[s*48+d] = 0.0f;
    }
}


/* ---- DEAD CODE, NOT USED. Kept only so the numbers stay checkable.
 * This builds the window-local modular ids of NonCausalViT3DDecoder (the "Sol-H3-VAE" class). Our checkpoint is
 * ViT3DDecoder, which uses create_token_ids GLOBAL ids (see compute_rope above), and that is what the decoder
 * actually runs: `rp` is pinned to 0. Measured both ways on the same take: modular ids 0.7105, global ids 0.7083.
 * Do NOT re-enable this without first confirming the checkpoint grew noncausal/window/block keys in its metadata.
 */
#define VAE_WINDOW       16   /* NonCausalViT3DDecoder(window=16)          */
#define VAE_LATENT_BLOCK  5   /* NonCausalViT3DDecoder(block=5)            */
#define VAE_TIME_SHIFT    2   /* NonCausalViT3DDecoder(time_shift=2)       */
/* Query-row chunk for attention scratch: scores/probs buffer is CHUNK x seq instead of seq x seq.
   At seq=24025 the full scratch is 2.3 GB x1 aliased (was x2), which pushed total VRAM to the
   8 GB paging cliff (blocks creep 11s -> 20s -> 100s as WDDM thrashes). Chunk=4096 rows (multiple
   of the 64-row GEMM tile) keeps every output element's K-accumulation order identical, so the
   chunked path is byte-identical to the unchunked one -- gated on block0 dump md5. */
#define VAE_ATTN_CHUNK 4096u

static void compute_rope_pass(float *cos_out, float *sin_out,
                              int lt, int lh, int lw, int seq_full, int s, int st) {
    float invf[8];
    for (int i = 0; i < 8; i++) invf[i] = 1.0f/powf(100.0f, 2.0f*i/16.0f);
    int idx = 0;
    for (int t = 0; t < lt; t++) for (int h = 0; h < lh; h++) for (int w = 0; w < lw; w++) {
        float pos[3] = {
            (float)(((t + st) % VAE_LATENT_BLOCK) + 0.5) / VAE_LATENT_BLOCK * 2.0f - 1.0f,
            (float)(((h + s)  % VAE_WINDOW)       + 0.5) / VAE_WINDOW       * 2.0f - 1.0f,
            (float)(((w + s)  % VAE_WINDOW)       + 0.5) / VAE_WINDOW       * 2.0f - 1.0f };
        float ang[48];
        for (int a = 0; a < 3; a++) for (int f = 0; f < 8; f++)
            ang[a*8+f] = 2.0f*3.14159265f*pos[a]*invf[f];
        for (int f = 0; f < 24; f++) ang[24+f] = ang[f];
        for (int d = 0; d < 48; d++) { cos_out[idx*48+d] = cosf(ang[d]); sin_out[idx*48+d] = sinf(ang[d]); }
        idx++;
    }
    for (int r = idx; r < seq_full; r++) for (int d = 0; d < 48; d++) { cos_out[r*48+d] = 1.0f; sin_out[r*48+d] = 0.0f; }
}

static void apply_rope_qk_norm(float *q, int seq, int heads, int head_dim,
                                const float *cos, const float *sin, int rope_dim) {
    for (int s = 0; s < seq; s++) {
        const float *c = cos + s*rope_dim, *sn = sin + s*rope_dim;
        for (int h = 0; h < heads; h++) {
            float *qh = q + (size_t)s*heads*head_dim + h*head_dim;
            float ss = 0; for (int d = 0; d < head_dim; d++) ss += qh[d]*qh[d];
            float sc = 1.0f/sqrtf(ss/head_dim + 1e-5f);   /* vae.py:299 eps=1e-5 for the qk RMSNorm */
            for (int d = 0; d < head_dim; d++) qh[d] *= sc;
            int half = rope_dim/2;
            for (int d = 0; d < half; d++) {
                float q0=qh[d], q1=qh[d+half];
                qh[d]       = q0*c[d] - q1*sn[d];
                qh[d+half]  = q1*c[d+half] + q0*sn[d+half];
            }
        }
    }
}

static void deinterleave_qkv(const float *qkv, float *q, float *k, float *v,
                              int seq, int heads, int head_dim) {
    size_t HD = (size_t)heads*head_dim;
    for (int s = 0; s < seq; s++) {
        const float *src = qkv + s*3*VAE_HIDDEN;
        for (int h = 0; h < heads; h++) {
            for (int d = 0; d < head_dim; d++) q[s*HD+h*head_dim+d] = src[h*3*head_dim+d];
            for (int d = 0; d < head_dim; d++) k[s*HD+h*head_dim+d] = src[h*3*head_dim+head_dim+d];
        }
        float *vd = v + s*HD;
        for (int h = 0; h < heads; h++) for (int d = 0; d < head_dim; d++)
            vd[h*head_dim+d] = src[h*3*head_dim+2*head_dim+d];
    }
}

typedef struct {
    wubumm_st_t *st;
    float *x_embed_w, *x_embed_b, *norm_out_w, *norm_out_b;
    float *proj_out_w, *proj_out_b, *reg_tokens, *post_quant_w, *post_quant_b;
    float *bn1[VAE_BLOCKS], *bn2[VAE_BLOCKS];
    float *bqkv_w[VAE_BLOCKS], *bqkv_b[VAE_BLOCKS];
    const uint16_t *bqkv_wh[VAE_BLOCKS];   /* zero-copy fp16 view, H3_F16QKV only */
    const uint16_t *bout_wh[VAE_BLOCKS];   /* zero-copy fp16 view, H3_F16OUT only */
    float *bout_w[VAE_BLOCKS], *bout_b[VAE_BLOCKS];
    float *bw1_w[VAE_BLOCKS], *bw1_b[VAE_BLOCKS];
    const uint16_t *bw1_wh[VAE_BLOCKS], *bw2_wh[VAE_BLOCKS];   /* zero-copy F16 view into the mmap */
    float *bw2_w[VAE_BLOCKS], *bw2_b[VAE_BLOCKS];
    float *scale1[VAE_BLOCKS], *scale2[VAE_BLOCKS];
} VAEWeights;

static int vae_load(VAEWeights *v, const char *path) {
    fprintf(stderr, "VAE-GPUv3: loading...\n");
    v->st = wubumm_st_open(path);
    if (!v->st) return -1;
    /* Dtype-tolerant on purpose. The Comfy-Org int8_convrot VAE stores decoder.x_embedder /
     * norm_out / proj_out as F32 while the fp16 build stores F16; demanding F16 here made the GPU
     * decoder refuse a checkpoint the CPU decoder reads fine, which is how a 28 s/block CPU loop
     * stayed the only working VAE path. h3vk2_wload_f32_direct widens F32/F16/BF16 in one place. */
    #define LOAD_F16(name, dst, cnt) do { \
        if (h3vk2_wload_f32_direct(v->st, name, dst, (int64_t)(cnt)) != 0) { \
            fprintf(stderr, "FAIL: %s\n", name); return -1; } \
    } while(0)

    /* INT8 linears: the Comfy-Org video VAE stores to_qkv/to_out/w1/w2 as I8 + `<name>_scale`
     * and ConvRot-rotates the weights, which is why it carried a .comfy_quant marker on every one.
     * The CPU decoder (wubumm_h3_vae_st.c) handles that by rotating ACTIVATIONS before each GEMM.
     * The GPU kernels have no such hook, so un-rotate on the way in instead: dequant to f32 with
     * wubumm_convrot_rotate_rows, and the dense GEMMs then see plain weights. Same bytes, one
     * division of labour -- and it is the only path that gets the 17-minute CPU decode off the
     * takes. Validity is not asserted: it is gated by comparing this decoder's output against the
     * CPU decoder's on the same latent. */
    int convrot = wubumm_st_find(v->st, "decoder.transformer_blocks.0.attn.to_qkv.comfy_quant") ? 1 : 0;
    h3vk2_wload *wl = h3vk2_wload_create(NULL, convrot);
    fprintf(stderr, "  VAE int8 linears: convrot=%d\n", convrot);
    #define LOAD_W(name, dst, cnt, rows, cols) do { \
        const st_tensor_info_t *ti_ = wubumm_st_find(v->st, name); \
        if (!ti_) { fprintf(stderr, "FAIL: missing %s\n", name); return -1; } \
        if (ti_->dtype != ST_DTYPE_I8) { \
            if (h3vk2_wload_f32_direct(v->st, name, dst, (int64_t)(cnt)) != 0) { \
                fprintf(stderr, "FAIL: %s\n", name); return -1; } \
        } else { \
            if ((int64_t)(rows) * (int64_t)(cols) != (int64_t)(cnt)) { \
                fprintf(stderr, "FAIL: %s shape %lldx%lld != %lld\n", name, \
                        (long long)(rows), (long long)(cols), (long long)(cnt)); return -1; } \
            char sc_[300]; snprintf(sc_, sizeof sc_, "%s_scale", name); \
            int64_t nsc_ = 0; float *scale_ = wubumm_st_get_f32(v->st, sc_, &nsc_); \
            if (!scale_ || nsc_ < (int64_t)(rows)) { \
                fprintf(stderr, "FAIL: %s (scale %lld rows %lld)\n", sc_, (long long)nsc_, \
                        (long long)(rows)); free(scale_); return -1; } \
            const int8_t *src_ = (const int8_t *)(v->st->data + v->st->data_offset + ti_->offset); \
            h3vk2_wload_dequant_rows(wl, dst, src_, scale_, (int)(rows), (int)(cols)); \
            free(scale_); \
        } \
    } while(0)
    v->x_embed_w = malloc(VAE_HIDDEN*VAE_LATENT*sizeof(float));
    v->x_embed_b = malloc(VAE_HIDDEN*sizeof(float));
    v->norm_out_w = malloc(VAE_HIDDEN*sizeof(float));
    v->norm_out_b = malloc(VAE_HIDDEN*sizeof(float));
    v->proj_out_w = malloc(VAE_OUT*VAE_HIDDEN*sizeof(float));
    v->proj_out_b = malloc(VAE_OUT*sizeof(float));
    v->reg_tokens = malloc(VAE_REG_TOK*VAE_HIDDEN*sizeof(float));
    v->post_quant_w = malloc(VAE_LATENT*VAE_LATENT*sizeof(float));
    v->post_quant_b = malloc(VAE_LATENT*sizeof(float));
    LOAD_F16("decoder.x_embedder.weight", v->x_embed_w, VAE_HIDDEN*VAE_LATENT);
    LOAD_F16("decoder.x_embedder.bias", v->x_embed_b, VAE_HIDDEN);
    LOAD_F16("decoder.norm_out.weight", v->norm_out_w, VAE_HIDDEN);
    LOAD_F16("decoder.norm_out.bias", v->norm_out_b, VAE_HIDDEN);
    LOAD_F16("decoder.proj_out.weight", v->proj_out_w, VAE_OUT*VAE_HIDDEN);
    LOAD_F16("decoder.proj_out.bias", v->proj_out_b, VAE_OUT);
    LOAD_F16("decoder.register_tokens", v->reg_tokens, VAE_REG_TOK*VAE_HIDDEN);
    { float *pq = malloc(576*sizeof(float)); LOAD_F16("post_quant_conv.weight", pq, 576); memcpy(v->post_quant_w, pq, 576*sizeof(float)); free(pq); }
    LOAD_F16("post_quant_conv.bias", v->post_quant_b, VAE_LATENT);
    for (int i = 0; i < VAE_BLOCKS; i++) {
        char n[256];
        v->bn1[i]=malloc(VAE_HIDDEN*sizeof(float)); v->bn2[i]=malloc(VAE_HIDDEN*sizeof(float));
        v->bqkv_w[i]=malloc(3LL*VAE_HIDDEN*VAE_HIDDEN*sizeof(float)); v->bqkv_b[i]=malloc(3LL*VAE_HIDDEN*sizeof(float));
        v->bout_w[i]=malloc((size_t)VAE_HIDDEN*VAE_HIDDEN*sizeof(float)); v->bout_b[i]=malloc(VAE_HIDDEN*sizeof(float));
        v->bw1_w[i]=malloc((size_t)VAE_FF_OUT*VAE_HIDDEN*sizeof(float)); v->bw1_b[i]=malloc(VAE_FF_OUT*sizeof(float));
        v->bw2_w[i]=malloc((size_t)VAE_HIDDEN*VAE_FF_HID*sizeof(float)); v->bw2_b[i]=malloc(VAE_HIDDEN*sizeof(float));
        v->scale1[i]=malloc(VAE_HIDDEN*sizeof(float)); v->scale2[i]=malloc(VAE_HIDDEN*sizeof(float));
        snprintf(n,256,"decoder.transformer_blocks.%d.norm1.weight",i); LOAD_F16(n,v->bn1[i],VAE_HIDDEN);
        snprintf(n,256,"decoder.transformer_blocks.%d.norm2.weight",i); LOAD_F16(n,v->bn2[i],VAE_HIDDEN);
        snprintf(n,256,"decoder.transformer_blocks.%d.attn.to_qkv.weight",i); LOAD_W(n,v->bqkv_w[i],3LL*VAE_HIDDEN*VAE_HIDDEN,3LL*VAE_HIDDEN,VAE_HIDDEN);
        v->bqkv_wh[i] = getenv("H3_NO_F16QKV") ? NULL : wubumm_st_get_f16_raw(v->st, n, NULL);
        snprintf(n,256,"decoder.transformer_blocks.%d.attn.to_qkv.bias",i); LOAD_F16(n,v->bqkv_b[i],3LL*VAE_HIDDEN);
        snprintf(n,256,"decoder.transformer_blocks.%d.attn.to_out.weight",i); LOAD_W(n,v->bout_w[i],(int64_t)VAE_HIDDEN*VAE_HIDDEN,VAE_HIDDEN,VAE_HIDDEN);
        v->bout_wh[i] = (getenv("H3_F16OUT") || getenv("H3_VAE_GLOBAL") == NULL) ? wubumm_st_get_f16_raw(v->st, n, NULL) : NULL;   /* tiled mode persists fp16 out weights */
        snprintf(n,256,"decoder.transformer_blocks.%d.attn.to_out.bias",i); LOAD_F16(n,v->bout_b[i],VAE_HIDDEN);
        snprintf(n,256,"decoder.transformer_blocks.%d.ff.w1.weight",i); LOAD_W(n,v->bw1_w[i],(int64_t)VAE_FF_OUT*VAE_HIDDEN,VAE_FF_OUT,VAE_HIDDEN);
        v->bw1_wh[i] = getenv("H3_NO_F16FF") ? NULL : wubumm_st_get_f16_raw(v->st, n, NULL);
        snprintf(n,256,"decoder.transformer_blocks.%d.ff.w1.bias",i); LOAD_F16(n,v->bw1_b[i],VAE_FF_OUT);
        snprintf(n,256,"decoder.transformer_blocks.%d.ff.w2.weight",i); LOAD_W(n,v->bw2_w[i],(int64_t)VAE_HIDDEN*VAE_FF_HID,VAE_HIDDEN,VAE_FF_HID);
        v->bw2_wh[i] = getenv("H3_NO_F16FF") ? NULL : wubumm_st_get_f16_raw(v->st, n, NULL);
        snprintf(n,256,"decoder.transformer_blocks.%d.ff.w2.bias",i); LOAD_F16(n,v->bw2_b[i],VAE_HIDDEN);
        snprintf(n,256,"decoder.transformer_blocks.%d.scale1",i); LOAD_F16(n,v->scale1[i],VAE_HIDDEN);
        snprintf(n,256,"decoder.transformer_blocks.%d.scale2",i); LOAD_F16(n,v->scale2[i],VAE_HIDDEN);
    }
    fprintf(stderr, "  loaded OK\n");
    return 0;
    #undef LOAD_F16
}


/* A view of an existing buffer starting `off` BYTES in. The engine honours buf->offset (verified), so a
 * per-head GEMM slice is just a view -- no repack of the whole tensor. Copy the struct, then move the offset:
 * never build one positionally, that silently zeroes the field (see handoff hazard list). */
static wubumm_vk_buf_t h3_view(const wubumm_vk_buf_t *base, size_t off) {
    wubumm_vk_buf_t v = *base;
    v.offset = base->offset + off;
    /* The descriptor is written as (offset, range=size). Leaving size at the FULL base length makes
     * offset+range exceed the buffer for every head after the first, which is an invalid binding: the
     * dispatches then do nothing and the attention output reads back as zeros. Shrink to what is left. */
    if (v.size > off) v.size -= off;
    else v.size = 0;
    return v;
}

/* Attention as GEMMs, one head at a time, all dispatches RECORDED into the block's single command buffer.
 *   S   = Q_h @ K_h^T      gemm(M=N, N=N, K=HD)   -- B is [N][K] row-major, so K^T needs no transpose
 *   P   = softmax_rows(S)  registered row softmax
 *   VT  = transpose(V_h)   registered 16x16 transpose
 *   OUT = P @ VT^T         gemm(M=N, N=HD, K=N)
 * q/k/v must be head-major for A and B to be contiguous, hence the two repacks.
 * Measured: 32 heads x (QK 0.257 ms + AV 0.359 ms) = 19.7 ms of kernel time vs 208 ms for the bespoke kernel. */
static void h3_attn_gemm_block(wubumm_vk_ctx_t *vk, wubumm_vk_buf_t *q, wubumm_vk_buf_t *k,
                               wubumm_vk_buf_t *v, wubumm_vk_buf_t *out,
                               wubumm_vk_buf_t *qh, wubumm_vk_buf_t *kh, wubumm_vk_buf_t *vh,
                               wubumm_vk_buf_t *vt, wubumm_vk_buf_t *sc, wubumm_vk_buf_t *pr,
                               wubumm_vk_buf_t *oh, uint32_t N, uint32_t DIM, uint32_t HEADS, uint32_t HD) {
    uint32_t rp[5];
    rp[0] = N; rp[1] = DIM; rp[2] = HEADS; rp[3] = HD;
    uint32_t rg = (N * DIM + 255u) / 256u;

    rp[4] = 0u;  /* token-major -> head-major */
    wubumm_vk_buf_t *bq[2] = { q, qh }; wubumm_vk_dispatch(vk, g_sh_repack, bq, 2, rp, 5, rg, 1, 1);
    wubumm_vk_buf_t *bk[2] = { k, kh }; wubumm_vk_dispatch(vk, g_sh_repack, bk, 2, rp, 5, rg, 1, 1);
    wubumm_vk_buf_t *bv[2] = { v, vh }; wubumm_vk_dispatch(vk, g_sh_repack, bv, 2, rp, 5, rg, 1, 1);

    size_t head_bytes = (size_t)N * HD * sizeof(float);
    float scl = 1.0f / sqrtf((float)HD); uint32_t sbits; memcpy(&sbits, &scl, 4);
    /* Coopmat attention: full query chunks via tensor cores over keys padded to 128
       (zero K/V pad rows, masked softmax); the remainder chunk keeps the f32 tiled path. */
    int attn_cmat = (g_attn_qh16 && g_attn_kvh16 && g_attn_vth16 && g_attn_ph16);
    if (attn_cmat && g_sh_trk_f16 < 0) g_sh_trk_f16 = wubumm_vk_shader_id(vk, "h3_vae_transpose_k_f16_shader");
    if (attn_cmat && g_sh_trk_f16 < 0) attn_cmat = 0;
    uint32_t padSeq = attn_cmat ? ((N + 127u) & ~127u) : N;
    /* Single-chunk coopmat (tiles): oh uses a padded head stride so PV pad rows stay inside
       their head slice; the out-repack reads with the same padded stride. Multi-chunk global
       keeps stride N (oh allocated N-strided there). */
    int oh_padded = (attn_cmat && N <= VAE_ATTN_CHUNK);
    size_t oh_head_bytes = (size_t)(oh_padded ? padSeq : N) * HD * sizeof(float);
    for (uint32_t h = 0; h < HEADS; h++) {
        wubumm_vk_buf_t kv_ = h3_view(kh, (size_t)h * head_bytes);
        wubumm_vk_buf_t vv_ = h3_view(vh, (size_t)h * head_bytes);

        /* V^T for this head: [HD][N] so it fits the GEMM's B = [N_out][K] shape */
        uint32_t pt[2] = { HD, N };
        wubumm_vk_buf_t *b3[2] = { &vv_, vt };
        /* Grid is (x=d, y=n) because the shader reads tid.x as d and tid.y as n: x must span HEAD_DIM and y
         * must span N. They were swapped, so only the first 64 of 1797 keys were transposed and P@V^T summed
         * 1733 stale entries -- the attention output came out at 0.10 of the right amplitude. */
        wubumm_vk_dispatch(vk, g_sh_transpose_k, b3, 2, pt, 2, (HD + 15u) / 16u, (N + 15u) / 16u, 1);

        if (attn_cmat) {
            /* V^T in f16 at padded stride: cast V slice, transpose. Pad rows/cols stay zero
               from the allocation-time zeroing in main (casts/transpose write real rows only). */
            wubumm_vk_f32_to_f16(vk, g_attn_kvh16, &vv_, N*HD);
            uint32_t pt16[3] = { HD, N, padSeq };
            wubumm_vk_buf_t *bt16[2] = { g_attn_kvh16, g_attn_vth16 };
            wubumm_vk_dispatch(vk, g_sh_trk_f16, bt16, 2, pt16, 3, (HD + 15u) / 16u, (N + 15u) / 16u, 1);
            /* K in f16 padded (reuse kvh16): cast only, pad rows remain zero. */
            wubumm_vk_f32_to_f16(vk, g_attn_kvh16, &kv_, N*HD);
        }

        /* scores -> softmax -> P@V^T over query-row chunks, so the [rows x N] scratch stays
           chunk-sized instead of seq x seq (see VAE_ATTN_CHUNK). Chunk is a multiple of the
           64-row GEMM tile and per-element K accumulation order does not depend on M tiling,
           so output is identical to the unchunked path (gated on block0 dump md5). */
        for (uint32_t co = 0; co < N; co += VAE_ATTN_CHUNK) {
            uint32_t rows = (N - co < VAE_ATTN_CHUNK) ? (N - co) : VAE_ATTN_CHUNK;
            size_t coff = (size_t)co * HD * sizeof(float);
            wubumm_vk_buf_t qv_ = h3_view(qh, (size_t)h * head_bytes + coff);
            wubumm_vk_buf_t ov_ = h3_view(oh, (size_t)h * oh_head_bytes + coff);

            uint32_t padRows = (rows + 127u) & ~127u;
            if (attn_cmat && (rows == VAE_ATTN_CHUNK || (oh_padded && co == 0))) {
                wubumm_vk_f32_to_f16(vk, g_attn_qh16, &qv_, rows*HD);
                int r1 = wubumm_vk_gemm_coopmat_v6(vk, sc, g_attn_qh16, g_attn_kvh16, padRows, padSeq, HD);
                uint32_t pm[4] = { padSeq, sbits, padRows, N };
                wubumm_vk_buf_t *b2[2] = { sc, pr };
                wubumm_vk_dispatch(vk, g_sh_softmax_rows, b2, 2, pm, 4, padRows, 1, 1);
                wubumm_vk_f32_to_f16(vk, g_attn_ph16, sc, (uint32_t)((size_t)padRows*padSeq));
                int r2 = wubumm_vk_gemm_coopmat_v6(vk, &ov_, g_attn_ph16, g_attn_vth16, padRows, HD, padSeq);
                if (r1 == 0 && r2 == 0) continue;
                fprintf(stderr, "VAE-CMAT attn head %u chunk %u failed (%d/%d) - f32 chunk\n", h, co, r1, r2);
                attn_cmat = 0;
            }

            uint32_t ps[6] = { rows, N, HD, 0u, 0u, 0u };
            wubumm_vk_buf_t *b1[3] = { &qv_, &kv_, sc };
            wubumm_vk_dispatch(vk, g_sh_gemm, b1, 3, ps, 6, (N + 63u) / 64u, (rows + 63u) / 64u, 1);

            /* softmax over the key axis; push {stride, scale bits, rows in this chunk, valid cols} */
            uint32_t pm[4] = { N, sbits, rows, N };
            wubumm_vk_buf_t *b2[2] = { sc, pr };
            wubumm_vk_dispatch(vk, g_sh_softmax_rows, b2, 2, pm, 4, rows, 1, 1);

            /* P @ V^T -> head-major output */
            uint32_t po[6] = { rows, HD, N, 0u, 0u, 0u };
            wubumm_vk_buf_t *b4[3] = { pr, vt, &ov_ };
            wubumm_vk_dispatch(vk, g_sh_gemm, b4, 3, po, 6, (HD + 63u) / 64u, (rows + 63u) / 64u, 1);
        }
        if (attn_cmat && !oh_padded) { wubumm_vk_record_flush(vk); wubumm_vk_record_begin(vk); }
    }

    rp[4] = 1u;  /* head-major -> token-major */
    if (oh_padded) rp[0] = padSeq;
    wubumm_vk_buf_t *bo[2] = { oh, out };
    wubumm_vk_dispatch(vk, g_sh_repack, bo, 2, rp, 5, oh_padded ? (padSeq*DIM+255u)/256u : rg, 1, 1);
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "Usage: %s <safetensors> <latents> <output> [nblocks]\n", argv[0]); return 1; }
    int num_blocks = 1; if (argc > 4) num_blocks = atoi(argv[4]);
    if (num_blocks < 1 || num_blocks > VAE_BLOCKS) {
        fprintf(stderr, "bad block count %d: checkpoint has %d decoder blocks\n", num_blocks, VAE_BLOCKS);
        return 1;
    }

    VAEWeights *w = calloc(1, sizeof(VAEWeights));
    if (vae_load(w, argv[1]) != 0) return 1;
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) return 1;
    fprintf(stderr, "VK: %s\n", wubumm_vk_device_name(vk));
    if (vae_resolve_shaders(vk) != 0) return 1;
    wubumm_vk_set_strict(1);

    FILE *f = fopen(argv[2], "rb");
    int dims[2]; fread(dims, 8, 1, f);
    int seq_lat = dims[0];
    float *latents = malloc(seq_lat*dims[1]*sizeof(float));
    fread(latents, sizeof(float), seq_lat*dims[1], f); fclose(f);

    float *latents_pq = malloc(seq_lat*VAE_LATENT*sizeof(float));
    for (int s = 0; s < seq_lat; s++) for (int c = 0; c < VAE_LATENT; c++) {
        float sum = w->post_quant_b[c];
        for (int k = 0; k < VAE_LATENT; k++) sum += latents[s*VAE_LATENT+k]*w->post_quant_w[c*VAE_LATENT+k];
        latents_pq[s*VAE_LATENT+c] = sum;
    } free(latents);
    /* Stage dump for 1:1 bisection against the reference's post_quant_conv output. */
    if (getenv("H3_DUMP_PQ")) {
        FILE *dp = fopen("build/c11_pq.bin", "wb");
        if (dp) { fwrite(latents_pq, sizeof(float), (size_t)seq_lat*VAE_LATENT, dp); fclose(dp); }
    }

    /* Geometry was `int lt=7, lh=16, lw=28` -- hardcoded, so this decoder could only ever render one
     * resolution and silently produced 3136 tokens (7x16x28) for a 16576-token latent. It is now read
     * from the caller: [T H W] as args 5-7, and the row count of the input file is the authority. */
    int lt = (argc > 5) ? atoi(argv[5]) : 7;
    int lh = (argc > 6) ? atoi(argv[6]) : 16;
    int lw = (argc > 7) ? atoi(argv[7]) : 28;
    if (lt <= 0 || lh <= 0 || lw <= 0) { fprintf(stderr, "bad geometry %dx%dx%d\n", lt, lh, lw); return 1; }
    if (seq_lat != lt * lh * lw) {
        fprintf(stderr, "geometry mismatch: input holds %d latent rows, %dx%dx%d needs %d\n",
                seq_lat, lt, lh, lw, lt * lh * lw);
        return 1;
    }
    /* Temporal pad (tiled mode): reference _decode_temporal_chunks pads the latent tail with
       repeats of the last token. Global mode keeps the legacy unpadded sequence. */
    int tiled_pre = getenv("H3_VAE_GLOBAL") == NULL;
    int pad_tokens = 0, num_chunks = 1;
    if (tiled_pre) h3v_temporal_chunks(lt, &pad_tokens, &num_chunks);
    int lt_pad = lt + pad_tokens;
    if (tiled_pre && pad_tokens > 0) {
        float *pq2 = realloc(latents_pq, (size_t)lt_pad*lh*lw*VAE_LATENT*sizeof(float));
        if (!pq2) { fprintf(stderr, "pq pad: realloc failed\n"); return 1; }
        latents_pq = pq2;
        for (int t = lt; t < lt_pad; t++)
            memcpy(latents_pq + (size_t)t*lh*lw*VAE_LATENT,
                   latents_pq + (size_t)(lt-1)*lh*lw*VAE_LATENT,
                   (size_t)lh*lw*VAE_LATENT*sizeof(float));
    }
    int num_patches=lt*lh*lw, seq_full=(tiled_pre? lt_pad*lh*lw : num_patches)+VAE_SUFFIX;
    int emb_n = seq_full - VAE_SUFFIX;
    /* Tile size (env H3_VAE_TILE_PX, default 256): per-tile token count drives ALL scratch
     * sizing below. The old literal 7*16*16 sized buffers for 256px tiles only -- a 512px
     * tile silently overflowed every tile buffer ~4x (cos 0.689 vs the 256px output). */
    int tile_px = 256;
    { const char *e = getenv("H3_VAE_TILE_PX"); if (e && atoi(e) > 0) tile_px = atoi(e); }
    if (tile_px % 16 != 0 || tile_px <= 64) { fprintf(stderr, "H3_VAE_TILE_PX=%d invalid (multiple of 16 and >64 required; overlap is 64px)\n", tile_px); return 1; }
    int seq_alloc = tiled_pre ? (7*(tile_px/16)*(tile_px/16) + VAE_SUFFIX) : seq_full;
    size_t xa_bytes = (size_t)seq_alloc*VAE_HIDDEN*sizeof(float);
    size_t x_bytes=(size_t)seq_full*VAE_HIDDEN*sizeof(float);
    size_t hd_bytes=(size_t)seq_full*VAE_HEADS*VAE_HEAD_DIM*sizeof(float);
    size_t qkv_bytes=(size_t)seq_full*3*VAE_HIDDEN*sizeof(float);
    size_t ff_out_bytes=(size_t)seq_full*VAE_FF_OUT*sizeof(float);
    size_t ff_hid_bytes=(size_t)seq_full*VAE_FF_HID*sizeof(float);
    size_t out_bytes=(size_t)seq_full*VAE_OUT*sizeof(float);

    float *rope_cos=malloc(seq_full*VAE_ROPE_DIM*sizeof(float));
    float *rope_sin=malloc(seq_full*VAE_ROPE_DIM*sizeof(float));
    compute_rope(rope_cos, rope_sin, lt, lh, lw, seq_full);
    /* Pass B: the half-window / time-shifted ids the odd layers use. */
    float *rope2_cos=malloc(seq_full*VAE_ROPE_DIM*sizeof(float));
    float *rope2_sin=malloc(seq_full*VAE_ROPE_DIM*sizeof(float));
    compute_rope_pass(rope2_cos, rope2_sin, lt, lh, lw, seq_full, VAE_WINDOW/2, VAE_TIME_SHIFT);
    if (getenv("H3_DUMP_ROPE")) {
        FILE *fc = fopen("build/c11_rope_cos.bin","wb"), *fs = fopen("build/c11_rope_sin.bin","wb");
        if (fc) { fwrite(rope_cos,4,(size_t)seq_full*VAE_ROPE_DIM,fc); fclose(fc); }
        if (fs) { fwrite(rope_sin,4,(size_t)seq_full*VAE_ROPE_DIM,fs); fclose(fs); }
        fprintf(stderr,"ROPE dumped %d x %d\n", seq_full, VAE_ROPE_DIM);
    }

    /* GPU buffers */
    wubumm_vk_buf_t *gpu_x = wubumm_vk_buf_create(vk, x_bytes, 0);
    wubumm_vk_buf_t *gpu_norm1 = wubumm_vk_buf_create(vk, tiled_pre ? xa_bytes : x_bytes, 0);
    wubumm_vk_buf_t *gpu_n1_w_single = wubumm_vk_buf_create(vk, VAE_HIDDEN*sizeof(float), 0);
    wubumm_vk_buf_t *gpu_n2_w_single = wubumm_vk_buf_create(vk, VAE_HIDDEN*sizeof(float), 0);
    wubumm_vk_buf_t *gpu_qkv = wubumm_vk_buf_create(vk, tiled_pre ? (size_t)(((seq_alloc+255u)&~255u))*3*VAE_HIDDEN*sizeof(float) : qkv_bytes, 0);
    /* attention-as-GEMM scratch: head-major q/k/v/o plus per-head scores/probs and a V^T staging buffer */
    /* ON by default: verified cos 0.999992 on a full 36-block tile, block 0.339 -> 0.192 s.
     * H3_NO_ATTN_GEMM=1 falls back to the bespoke attention shader. */
    int attn_gemm = getenv("H3_NO_ATTN_GEMM") == NULL;
    size_t aqkv_b = (size_t)seq_full*VAE_HEADS*VAE_HEAD_DIM*sizeof(float);
    /* Coopmat (H3_VAE_CMAT): rows and keys padded to 128; ff1/tmp/sc sized padded at creation. */
    int vae_cmat = getenv("H3_VAE_CMAT") != NULL;
    /* Tiled decode (default): production reference semantics (Comfy tiled_decode + ncnn):
       spatial 256px tiles, per-tile rope ids, overlap blends. Global single-pass grids even
       on known-good latents (roundtrip-verified). H3_VAE_GLOBAL=1 keeps the legacy path. */
    int tiled = getenv("H3_VAE_GLOBAL") == NULL;
    if (tiled && !vae_cmat) { vae_cmat = 1; fprintf(stderr, "VAE tiled mode: forcing coopmat FFN path (fp16 weights persist across tiles)\n"); }
    uint32_t padM = vae_cmat ? (uint32_t)(((size_t)seq_full + 127u) & ~(size_t)127u) : (uint32_t)seq_full;
    /* Tile-sized activation budget (tiled mode): max tile = 7 clip tokens x 16x16 latent + suffix.
       Persistent fp16 weights already hold ~4.8 GB; full-seq activations would push past 8 GB. */
    uint32_t padM_alloc = tiled_pre ? (uint32_t)(((size_t)seq_alloc + 255u) & ~(size_t)255u) : padM;
    size_t aqkv_b_tile = (size_t)seq_alloc*VAE_HEADS*VAE_HEAD_DIM*sizeof(float);
    size_t asc_b_tile = (((size_t)seq_alloc + 127u) & ~(size_t)127u)*(size_t)padM_alloc*sizeof(float);
    size_t asc_rows = (size_t)seq_full < (size_t)VAE_ATTN_CHUNK ? (size_t)seq_full : (size_t)VAE_ATTN_CHUNK;
    if (vae_cmat && asc_rows < (size_t)VAE_ATTN_CHUNK) asc_rows = (asc_rows + 127u) & ~(size_t)127u;   /* padRows for single-chunk coopmat */
    size_t asc_b  = asc_rows*(size_t)padM*sizeof(float);   /* chunked scratch, see VAE_ATTN_CHUNK */
    wubumm_vk_buf_t *gpu_qh = attn_gemm ? wubumm_vk_buf_create(vk, tiled_pre ? aqkv_b_tile : aqkv_b, 0) : NULL;
    wubumm_vk_buf_t *gpu_kh = attn_gemm ? wubumm_vk_buf_create(vk, tiled_pre ? aqkv_b_tile : aqkv_b, 0) : NULL;
    wubumm_vk_buf_t *gpu_vh = attn_gemm ? wubumm_vk_buf_create(vk, tiled_pre ? aqkv_b_tile : aqkv_b, 0) : NULL;
    wubumm_vk_buf_t *gpu_oh = attn_gemm ? wubumm_vk_buf_create(vk, vae_cmat ? (size_t)VAE_HEADS*(((seq_alloc+127u)&~127u))*VAE_HEAD_DIM*sizeof(float) : (tiled_pre ? aqkv_b_tile : aqkv_b), 0) : NULL;
    wubumm_vk_buf_t *gpu_vt = attn_gemm ? wubumm_vk_buf_create(vk, (size_t)(tiled_pre ? seq_alloc : seq_full)*VAE_HEAD_DIM*sizeof(float), 0) : NULL;
    wubumm_vk_buf_t *gpu_sc = attn_gemm ? wubumm_vk_buf_create(vk, tiled_pre ? asc_b_tile : asc_b, 0) : NULL;
    /* gpu_pr ALIASES gpu_sc (same buffer), it does not own a second seq^2 allocation.
       h3_vae_softmax_rows is in-place safe: passes 1-2 only read S, and pass 3 writes
       P[base+i] from S[base+i] for the same element in the same thread, so nothing is
       read after being overwritten. The separate 2.3 GB probs buffer at seq=24025 was
       starving gpu_ff1/gpu_ff2 into DEVICE_LOCAL allocation FAILURE -> host-visible
       fallback (m4prof1.log), which put the FFN GEMM output on PCIe. One scratch
       buffer frees 2.3 GB and lets ff1/ff2 (1.57 GB + 787 MB) stay device-local. */
    wubumm_vk_buf_t *gpu_pr = gpu_sc;
    wubumm_vk_buf_t *gpu_q = wubumm_vk_buf_create(vk, tiled_pre ? aqkv_b_tile : hd_bytes, 0);
    wubumm_vk_buf_t *gpu_k = wubumm_vk_buf_create(vk, tiled_pre ? aqkv_b_tile : hd_bytes, 0);
    wubumm_vk_buf_t *gpu_v = wubumm_vk_buf_create(vk, tiled_pre ? aqkv_b_tile : hd_bytes, 0);
    wubumm_vk_buf_t *gpu_attn = wubumm_vk_buf_create(vk, vae_cmat ? (size_t)(((seq_alloc+127u)&~127u))*VAE_HIDDEN*sizeof(float) : (tiled_pre ? xa_bytes : x_bytes), 0);
    size_t rope_bytes = (size_t)seq_full*VAE_ROPE_DIM*sizeof(float);
    size_t rope_bytes_alloc = tiled_pre ? (size_t)seq_alloc*VAE_ROPE_DIM*sizeof(float) : rope_bytes;
    wubumm_vk_buf_t *gpu_rope_cos = wubumm_vk_buf_create(vk, rope_bytes_alloc, 0);
    wubumm_vk_buf_t *gpu_rope_sin = wubumm_vk_buf_create(vk, rope_bytes_alloc, 0);
    if (!tiled_pre) {
        wubumm_vk_buf_upload(vk, gpu_rope_cos, rope_cos, rope_bytes);
        wubumm_vk_buf_upload(vk, gpu_rope_sin, rope_sin, rope_bytes);
    }
    wubumm_vk_buf_t *gpu_rope2_cos = wubumm_vk_buf_create(vk, rope_bytes, 0);
    wubumm_vk_buf_t *gpu_rope2_sin = wubumm_vk_buf_create(vk, rope_bytes, 0);
    wubumm_vk_buf_upload(vk, gpu_rope2_cos, rope2_cos, rope_bytes);
    wubumm_vk_buf_upload(vk, gpu_rope2_sin, rope2_sin, rope_bytes);
    /* vae_cmat/padM defined at the asc scratch allocation above. */
    wubumm_vk_buf_t *gpu_norm2 = wubumm_vk_buf_create(vk, tiled_pre ? xa_bytes : x_bytes, 0);
    wubumm_vk_buf_t *gpu_ff1 = wubumm_vk_buf_create(vk, vae_cmat ? (size_t)(tiled_pre ? padM_alloc : padM)*VAE_FF_OUT*sizeof(float) : ff_out_bytes, 0);
    wubumm_vk_buf_t *gpu_ff2 = wubumm_vk_buf_create(vk, tiled_pre ? (size_t)seq_alloc*VAE_FF_HID*sizeof(float) : ff_hid_bytes, 0);
    wubumm_vk_buf_t *gpu_tmp = wubumm_vk_buf_create(vk, vae_cmat ? (size_t)(tiled_pre ? padM_alloc : padM)*VAE_HIDDEN*sizeof(float) : x_bytes, 0);
    if (getenv("H3_DBG_BUF")) {
        wubumm_vk_buf_t *probe[3] = { gpu_x, gpu_attn, gpu_tmp };
        const char *nm[3] = { "x", "attn", "tmp" };
        for (int pi = 0; pi < 3; pi++) {
            fprintf(stderr, "BUF %s buf=%llx mem=%llx off=%llu size=%llu alloc=%llu",
                    nm[pi], (unsigned long long)(uintptr_t)probe[pi]->buffer,
                    (unsigned long long)(uintptr_t)probe[pi]->memory,
                    (unsigned long long)probe[pi]->offset, (unsigned long long)probe[pi]->size,
                    (unsigned long long)probe[pi]->alloc);
            fputc(10, stderr);
        }
    }

    size_t wqkv_sz=3LL*VAE_HIDDEN*VAE_HIDDEN*sizeof(float);
    size_t wout_sz=(size_t)VAE_HIDDEN*VAE_HIDDEN*sizeof(float);
    size_t ww1_sz=(size_t)VAE_FF_OUT*VAE_HIDDEN*sizeof(float);
    size_t ww2_sz=(size_t)VAE_HIDDEN*VAE_FF_HID*sizeof(float);

    wubumm_vk_buf_t *gpu_bqkv_w_single = wubumm_vk_buf_create(vk, wqkv_sz, 0);
    int f16qkv = tiled ? 1 : (getenv("H3_NO_F16QKV") == NULL);   /* zero-copy fp16 weights: verified cos 0.999992; tiled forces on */
    int f16out = tiled ? 1 : (getenv("H3_NO_F16OUT") == NULL);   /* default on, verified per stage; tiled forces on */
    size_t nout_w = (size_t)VAE_HIDDEN*VAE_HIDDEN;
    wubumm_vk_buf_t *gpu_bout_wh_single = f16out ? wubumm_vk_buf_create(vk, nout_w*2, 0) : NULL;
    wubumm_vk_buf_t *gpu_attn_h = f16out ? wubumm_vk_buf_create(vk, (size_t)(tiled_pre ? seq_alloc : seq_full)*VAE_HIDDEN*2, 0) : NULL;
    size_t nqkv_w = (size_t)3*VAE_HIDDEN*VAE_HIDDEN;
    size_t nxact  = (size_t)seq_full*VAE_HIDDEN;
    wubumm_vk_buf_t *gpu_bqkv_wh_single = f16qkv ? wubumm_vk_buf_create(vk, nqkv_w*2, 0) : NULL;
    wubumm_vk_buf_t *gpu_norm1_h = f16qkv ? wubumm_vk_buf_create(vk, (size_t)(tiled_pre ? seq_alloc : seq_full)*VAE_HIDDEN*2, 0) : NULL;
    wubumm_vk_buf_t *gpu_bqkv_b_single = wubumm_vk_buf_create(vk, 3*VAE_HIDDEN*sizeof(float), 0);
    wubumm_vk_buf_t *gpu_bout_w_single = wubumm_vk_buf_create(vk, wout_sz, 0);
    wubumm_vk_buf_t *gpu_bout_b_single = wubumm_vk_buf_create(vk, VAE_HIDDEN*sizeof(float), 0);
    wubumm_vk_buf_t *gpu_bw1_w_single = wubumm_vk_buf_create(vk, ww1_sz, 0);
    wubumm_vk_buf_t *gpu_bw1_b_single = wubumm_vk_buf_create(vk, VAE_FF_OUT*sizeof(float), 0);
    wubumm_vk_buf_t *gpu_bw2_w_single = wubumm_vk_buf_create(vk, ww2_sz, 0);
    /* H3_F16FF: FFN weights stay F16 in VRAM (2 B/elem, no widening) and the activation is cast once. */
    /* OPT-IN for now: the f16 weight upload is wired but the FFN dispatches still read the f32 buffers, so
     * enabling it before those two gemm_f16 calls exist would make the block read stale VRAM. Turn on with
     * H3_F16FF=1 only once w1/w2 dispatch through g_sh_gemm_f16. */
    int f16ff = getenv("H3_F16FF") != NULL && g_sh_gemm_f16 >= 0 && g_sh_cast >= 0;
    wubumm_vk_buf_t *gpu_bw1_wh_single = (f16ff || vae_cmat) ? wubumm_vk_buf_create(vk, (size_t)VAE_FF_OUT*VAE_HIDDEN*2, 0) : NULL;
    wubumm_vk_buf_t *gpu_bw2_wh_single = (f16ff || vae_cmat) ? wubumm_vk_buf_create(vk, (size_t)VAE_HIDDEN*VAE_FF_HID*2, 0) : NULL;
    wubumm_vk_buf_t *gpu_ffa_h = f16ff ? wubumm_vk_buf_create(vk, (size_t)seq_full*VAE_HIDDEN*2, 0) : NULL;
    wubumm_vk_buf_t *gpu_ffh_h = f16ff ? wubumm_vk_buf_create(vk, (size_t)seq_full*VAE_FF_HID*2, 0) : NULL;
    /* Coopmat activation staging, padded rows (pad tails zeroed at cast time). */
    wubumm_vk_buf_t *gpu_norm2_h = vae_cmat ? wubumm_vk_buf_create(vk, (size_t)padM*VAE_HIDDEN*2, 0) : NULL;
    wubumm_vk_buf_t *gpu_ff2_h = vae_cmat ? wubumm_vk_buf_create(vk, (size_t)padM*VAE_FF_HID*2, 0) : NULL;
    /* Coopmat attention staging (see globals at top of file). */
    g_attn_qh16  = vae_cmat ? wubumm_vk_buf_create(vk, (size_t)VAE_ATTN_CHUNK*VAE_HEAD_DIM*2, 0) : NULL;
    g_attn_kvh16 = vae_cmat ? wubumm_vk_buf_create(vk, (size_t)padM*VAE_HEAD_DIM*2, 0) : NULL;
    g_attn_vth16 = vae_cmat ? wubumm_vk_buf_create(vk, (size_t)padM*VAE_HEAD_DIM*2, 0) : NULL;
    g_attn_ph16  = vae_cmat ? wubumm_vk_buf_create(vk, (size_t)VAE_ATTN_CHUNK*(tiled_pre ? padM_alloc : padM)*2, 0) : NULL;
    if (vae_cmat) { /* zero padded staging once: pad rows/cols stay zero (casts write real rows only) */
        wubumm_vk_buf_zero(vk, g_attn_kvh16, (size_t)padM*VAE_HEAD_DIM*2);
        wubumm_vk_buf_zero(vk, g_attn_vth16, (size_t)padM*VAE_HEAD_DIM*2);
        wubumm_vk_buf_zero(vk, g_attn_qh16, (size_t)VAE_ATTN_CHUNK*VAE_HEAD_DIM*2);
    }
    wubumm_vk_buf_t *gpu_bw2_b_single = wubumm_vk_buf_create(vk, VAE_HIDDEN*sizeof(float), 0);
    wubumm_vk_buf_t *gpu_s1_single = wubumm_vk_buf_create(vk, VAE_HIDDEN*sizeof(float), 0);
    wubumm_vk_buf_t *gpu_s2_single = wubumm_vk_buf_create(vk, VAE_HIDDEN*sizeof(float), 0);

    /* Permanent */
    wubumm_vk_buf_t *gpu_xew=wubumm_vk_buf_create(vk,VAE_HIDDEN*VAE_LATENT*sizeof(float),0);
    wubumm_vk_buf_t *gpu_xeb=wubumm_vk_buf_create(vk,VAE_HIDDEN*sizeof(float),0);
    wubumm_vk_buf_upload(vk,gpu_xew,w->x_embed_w,VAE_HIDDEN*VAE_LATENT*sizeof(float));
    wubumm_vk_buf_upload(vk,gpu_xeb,w->x_embed_b,VAE_HIDDEN*sizeof(float));
    wubumm_vk_buf_t *gpu_pow=wubumm_vk_buf_create(vk,VAE_OUT*VAE_HIDDEN*sizeof(float),0);
    wubumm_vk_buf_t *gpu_pob=wubumm_vk_buf_create(vk,VAE_OUT*sizeof(float),0);
    wubumm_vk_buf_upload(vk,gpu_pow,w->proj_out_w,VAE_OUT*VAE_HIDDEN*sizeof(float));
    wubumm_vk_buf_upload(vk,gpu_pob,w->proj_out_b,VAE_OUT*sizeof(float));
    wubumm_vk_buf_t *gpu_now=wubumm_vk_buf_create(vk,VAE_HIDDEN*sizeof(float),0);
    wubumm_vk_buf_t *gpu_nob=wubumm_vk_buf_create(vk,VAE_HIDDEN*sizeof(float),0);
    wubumm_vk_buf_upload(vk,gpu_now,w->norm_out_w,VAE_HIDDEN*sizeof(float));
    wubumm_vk_buf_upload(vk,gpu_nob,w->norm_out_b,VAE_HIDDEN*sizeof(float));

    /* x_embed */
    wubumm_vk_buf_t *gpu_lat=wubumm_vk_buf_create(vk,(size_t)emb_n*VAE_LATENT*sizeof(float),0);
    wubumm_vk_buf_upload(vk,gpu_lat,latents_pq,(size_t)emb_n*VAE_LATENT*sizeof(float));
    free(latents_pq);
    { uint32_t p[]={(uint32_t)emb_n,(uint32_t)VAE_HIDDEN,(uint32_t)VAE_LATENT,0,0,0};
      wubumm_vk_buf_t *b[]={gpu_lat,gpu_xew,gpu_x};
      vae_gemm(vk,b,p); }

    /* Bias + reg/cls on CPU (one-time) */
    float *cpu=x_bytes > qkv_bytes ? malloc(x_bytes) : malloc(qkv_bytes);
    wubumm_vk_buf_download(vk,gpu_x,cpu,x_bytes);
    for (int i=0;i<emb_n;i++) for (int j=0;j<VAE_HIDDEN;j++) cpu[i*VAE_HIDDEN+j]+=w->x_embed_b[j];
    memcpy(cpu+(size_t)emb_n*VAE_HIDDEN,w->reg_tokens,VAE_REG_TOK*VAE_HIDDEN*sizeof(float));
    memset(cpu+(size_t)(emb_n+VAE_REG_TOK)*VAE_HIDDEN,0,VAE_CLS_TOK*VAE_HIDDEN*sizeof(float));
    float *embed_full = NULL;
    if (tiled) {
        embed_full = malloc(x_bytes);
        if (!embed_full) { fprintf(stderr, "embed_full: malloc failed\n"); return 1; }
        memcpy(embed_full, cpu, x_bytes);
    } else {
        wubumm_vk_buf_upload(vk,gpu_x,cpu,x_bytes);
    }
    wubumm_vk_buf_destroy(vk,gpu_lat);
    if (getenv("H3_DUMP_EMBED")) {   /* stage 1 of the parity ladder: x_embedder output + suffix rows */
        FILE *fe=fopen("build/stage_embed_c11.bin","wb");
        if (fe){ fwrite(cpu,4,(size_t)seq_full*VAE_HIDDEN,fe); fclose(fe); }
        fprintf(stderr,"  STAGE dump: embed %d x %d", seq_full, VAE_HIDDEN); fputc(10, stderr); fflush(stderr);
    }

    fprintf(stderr,"  x_embed done\n"); fflush(stderr);

    LARGE_INTEGER freq,bs,be; QueryPerformanceFrequency(&freq); double total=0;

    /* Persistent per-block weights (tiled mode): uploaded once, reused across tiles. */
    wubumm_vk_buf_t *arr_bqkv_wh[VAE_BLOCKS] = {0}, *arr_bout_wh[VAE_BLOCKS] = {0};
    wubumm_vk_buf_t *arr_bw1_wh[VAE_BLOCKS] = {0}, *arr_bw2_wh[VAE_BLOCKS] = {0};
    wubumm_vk_buf_t *arr_bqkv_b[VAE_BLOCKS] = {0}, *arr_bout_b[VAE_BLOCKS] = {0};
    wubumm_vk_buf_t *arr_bw1_b[VAE_BLOCKS] = {0}, *arr_bw2_b[VAE_BLOCKS] = {0};
    wubumm_vk_buf_t *arr_s1[VAE_BLOCKS] = {0}, *arr_s2[VAE_BLOCKS] = {0};
    wubumm_vk_buf_t *arr_n1_w[VAE_BLOCKS] = {0}, *arr_n2_w[VAE_BLOCKS] = {0};
    if (tiled) {
        if (g_sh_gemm_f16 < 0 || g_sh_cast < 0) { fprintf(stderr, "VAE tiled: f16 GEMM unavailable (needs gemm_f16+cast)\n"); return 1; }
        for (int q = 0; q < VAE_BLOCKS; q++) {
            if (!w->bw1_wh[q] || !w->bw2_wh[q] || !w->bout_wh[q]) {
                fprintf(stderr, "VAE tiled: block %d missing fp16 weights (bw1/bw2/out) - tiled mode requires them (unset H3_NO_F16*)\n", q);
                return 1;
            }
            arr_bqkv_wh[q] = wubumm_vk_buf_create(vk, nqkv_w*2, 0);
            if (w->bqkv_wh[q]) wubumm_vk_buf_upload(vk, arr_bqkv_wh[q], (void*)w->bqkv_wh[q], nqkv_w*2);
            else { unsigned short *ph = malloc(nqkv_w*2); if (ph) { pack_half(w->bqkv_w[q], nqkv_w, ph); wubumm_vk_buf_upload(vk, arr_bqkv_wh[q], ph, nqkv_w*2); free(ph); } }
            arr_bqkv_b[q] = wubumm_vk_buf_create(vk, 3*VAE_HIDDEN*sizeof(float), 0);
            wubumm_vk_buf_upload(vk, arr_bqkv_b[q], w->bqkv_b[q], 3*VAE_HIDDEN*sizeof(float));
            arr_bout_wh[q] = wubumm_vk_buf_create(vk, nout_w*2, 0);
            wubumm_vk_buf_upload(vk, arr_bout_wh[q], (void*)w->bout_wh[q], nout_w*2);
            arr_bout_b[q] = wubumm_vk_buf_create(vk, VAE_HIDDEN*sizeof(float), 0);
            wubumm_vk_buf_upload(vk, arr_bout_b[q], w->bout_b[q], VAE_HIDDEN*sizeof(float));
            arr_bw1_wh[q] = wubumm_vk_buf_create(vk, (size_t)VAE_FF_OUT*VAE_HIDDEN*2, 0);
            wubumm_vk_buf_upload(vk, arr_bw1_wh[q], (const void*)w->bw1_wh[q], (size_t)VAE_FF_OUT*VAE_HIDDEN*2);
            arr_bw1_b[q] = wubumm_vk_buf_create(vk, VAE_FF_OUT*sizeof(float), 0);
            wubumm_vk_buf_upload(vk, arr_bw1_b[q], w->bw1_b[q], VAE_FF_OUT*sizeof(float));
            arr_bw2_wh[q] = wubumm_vk_buf_create(vk, (size_t)VAE_HIDDEN*VAE_FF_HID*2, 0);
            wubumm_vk_buf_upload(vk, arr_bw2_wh[q], (const void*)w->bw2_wh[q], (size_t)VAE_HIDDEN*VAE_FF_HID*2);
            arr_bw2_b[q] = wubumm_vk_buf_create(vk, VAE_HIDDEN*sizeof(float), 0);
            wubumm_vk_buf_upload(vk, arr_bw2_b[q], w->bw2_b[q], VAE_HIDDEN*sizeof(float));
            arr_s1[q] = wubumm_vk_buf_create(vk, VAE_HIDDEN*sizeof(float), 0);
            wubumm_vk_buf_upload(vk, arr_s1[q], w->scale1[q], VAE_HIDDEN*sizeof(float));
            arr_s2[q] = wubumm_vk_buf_create(vk, VAE_HIDDEN*sizeof(float), 0);
            wubumm_vk_buf_upload(vk, arr_s2[q], w->scale2[q], VAE_HIDDEN*sizeof(float));
            arr_n1_w[q] = wubumm_vk_buf_create(vk, VAE_HIDDEN*sizeof(float), 0);
            wubumm_vk_buf_upload(vk, arr_n1_w[q], w->bn1[q], VAE_HIDDEN*sizeof(float));
            arr_n2_w[q] = wubumm_vk_buf_create(vk, VAE_HIDDEN*sizeof(float), 0);
            wubumm_vk_buf_upload(vk, arr_n2_w[q], w->bn2[q], VAE_HIDDEN*sizeof(float));
        }
        fprintf(stderr, "VAE tiled: persistent weights uploaded for %d blocks\n", VAE_BLOCKS);
    }

    /* ---- Decode driver: temporal chunks x spatial tiles (tiled) / one global pass ---- */
    const int TOK_CHUNK = 5, TOK_OVL = 2;   /* ceil(17/4), (-3)%5: vae.py clip/token_drop defaults */
    const int PH = lh*16, PW = lw*16;
    h3v_seg_t segs[H3V_MAX_SEG];
    int nseg = 0, total_frames = 0;
    float *out_frames = NULL, *pending = NULL;
    int pending_n = 0, write_pos = 0;
    long seg_global = 0;   /* segment frames seen in order (written + pad-duplicates) */
    int pad_skipped = 0;
    h3v_tile_span_t *ytiles = NULL, *xtiles = NULL;
    int nytiles = 1, nxtiles = 1;
    if (tiled) {
        nseg = h3v_temporal_plan(lt, segs, H3V_MAX_SEG);
        if (nseg < 0 || nseg > H3V_MAX_SEG) { fprintf(stderr, "temporal plan failed (nseg=%d)\n", nseg); return 1; }
        total_frames = h3v_temporal_frame_count(lt);
        if (total_frames < 0) { fprintf(stderr, "temporal frame count failed\n"); return 1; }
        out_frames = malloc((size_t)total_frames*3*PH*PW*sizeof(float));
        pending = malloc((size_t)H3V_FRAME_OVERLAP*3*PH*PW*sizeof(float));
        if (!out_frames || !pending) { fprintf(stderr, "frame buffers: malloc failed\n"); return 1; }
        /* tile_px derived above (shared with seq_alloc sizing). Tile count bound: each step
         * advances tile_px-overlap(64) px, so n <= len/(tile_px-64) + slack. */
        ytiles = malloc(((size_t)(PH/(tile_px-64)) + 3) * sizeof *ytiles);
        xtiles = malloc(((size_t)(PW/(tile_px-64)) + 3) * sizeof *xtiles);
        nytiles = h3v_split_tiles(PH, tile_px, 64, 16, ytiles, PH/(tile_px-64) + 3);
        nxtiles = h3v_split_tiles(PW, tile_px, 64, 16, xtiles, PW/(tile_px-64) + 3);
        if (nytiles < 0 || nxtiles < 0) { fprintf(stderr, "split_tiles failed\n"); return 1; }
    } else {
        ytiles = malloc(sizeof *ytiles); xtiles = malloc(sizeof *xtiles);
        ytiles[0] = (h3v_tile_span_t){0, PH, 0};
        xtiles[0] = (h3v_tile_span_t){0, PW, 0};
    }
    fprintf(stderr, "VAE %s: %dx%d tiles, %d chunks, %d frames\n", tiled ? "tiled" : "global", nxtiles, nytiles, num_chunks, total_frames);
    float *tilebuf = malloc(x_bytes);
    if (!tilebuf) { fprintf(stderr, "tilebuf: malloc failed\n"); return 1; }
    float *output = NULL;
    for (int chunk = 0; chunk < num_chunks; chunk++) {
        int ct0 = tiled ? chunk*TOK_CHUNK : 0;
        int ct1 = tiled ? (ct0 + TOK_CHUNK + TOK_OVL < lt_pad ? ct0 + TOK_CHUNK + TOK_OVL : lt_pad) : lt_pad;
        int clip_tn = ct1 - ct0;
        float *canvas = NULL, *wcanvas = NULL;
        size_t canvas_elems = 0;
        if (tiled) {
            canvas_elems = (size_t)3*clip_tn*4*PH*PW;
            canvas = calloc(canvas_elems, sizeof(float));
            wcanvas = calloc(canvas_elems, sizeof(float));
            if (!canvas || !wcanvas) { fprintf(stderr, "canvas: malloc failed\n"); return 1; }
        }
        for (int tyi = 0; tyi < nytiles; tyi++) {
        for (int txi = 0; txi < nxtiles; txi++) {
            int th_px = ytiles[tyi].len, tw_px = xtiles[txi].len;
            if ((th_px % 16) || (tw_px % 16)) { fprintf(stderr, "VAE tile: non-latent-aligned tile %dx%d\n", th_px, tw_px); return 1; }
            int th = th_px/16, tw = tw_px/16;
            { int ty0l = ytiles[tyi].start/16, tx0l = xtiles[txi].start/16;
              if (ty0l + th > lh) th = lh - ty0l;
              if (tx0l + tw > lw) tw = lw - tx0l;
              if (th <= 0 || tw <= 0) { fprintf(stderr, "VAE tile: empty tile %d,%d\n", tyi, txi); return 1; } }
            seq_full = clip_tn*th*tw + VAE_SUFFIX;
            padM = vae_cmat ? (uint32_t)(((size_t)seq_full + (tiled ? 255u : 127u)) & ~(size_t)(tiled ? 255u : 127u)) : (uint32_t)seq_full;
            if (tiled) {
                compute_rope(rope_cos, rope_sin, clip_tn, th, tw, seq_full);
                wubumm_vk_buf_upload(vk, gpu_rope_cos, rope_cos, (size_t)seq_full*VAE_ROPE_DIM*sizeof(float));
                wubumm_vk_buf_upload(vk, gpu_rope_sin, rope_sin, (size_t)seq_full*VAE_ROPE_DIM*sizeof(float));
                for (int tt = 0; tt < clip_tn; tt++)
                    for (int hh = 0; hh < th; hh++)
                        for (int ww = 0; ww < tw; ww++) {
                            size_t srow = ((size_t)(ct0+tt)*lh + (ytiles[tyi].start/16 + hh))*lw + (xtiles[txi].start/16 + ww);
                            size_t drow = ((size_t)tt*th + hh)*tw + ww;
                            memcpy(tilebuf + drow*VAE_HIDDEN, embed_full + srow*VAE_HIDDEN, (size_t)VAE_HIDDEN*sizeof(float));
                        }
                memcpy(tilebuf + (size_t)clip_tn*th*tw*VAE_HIDDEN, embed_full + (size_t)emb_n*VAE_HIDDEN, (size_t)VAE_SUFFIX*VAE_HIDDEN*sizeof(float));
                wubumm_vk_buf_upload(vk, gpu_x, tilebuf, (size_t)seq_full*VAE_HIDDEN*sizeof(float));
            }
    for (int bl=0; bl<num_blocks; bl++) {
        /* Weight-buffer aliases (shadow the singles): persistent arrays in tiled mode. */
        wubumm_vk_buf_t *gpu_bqkv_w  = tiled ? NULL : gpu_bqkv_w_single;
        wubumm_vk_buf_t *gpu_bqkv_wh = tiled ? arr_bqkv_wh[bl] : gpu_bqkv_wh_single;
        wubumm_vk_buf_t *gpu_bqkv_b  = tiled ? arr_bqkv_b[bl] : gpu_bqkv_b_single;
        wubumm_vk_buf_t *gpu_bout_w  = tiled ? NULL : gpu_bout_w_single;
        wubumm_vk_buf_t *gpu_bout_wh = tiled ? arr_bout_wh[bl] : gpu_bout_wh_single;
        wubumm_vk_buf_t *gpu_bout_b  = tiled ? arr_bout_b[bl] : gpu_bout_b_single;
        wubumm_vk_buf_t *gpu_bw1_w   = tiled ? NULL : gpu_bw1_w_single;
        wubumm_vk_buf_t *gpu_bw1_wh  = tiled ? arr_bw1_wh[bl] : gpu_bw1_wh_single;
        wubumm_vk_buf_t *gpu_bw1_b   = tiled ? arr_bw1_b[bl] : gpu_bw1_b_single;
        wubumm_vk_buf_t *gpu_bw2_w   = tiled ? NULL : gpu_bw2_w_single;
        wubumm_vk_buf_t *gpu_bw2_wh  = tiled ? arr_bw2_wh[bl] : gpu_bw2_wh_single;
        wubumm_vk_buf_t *gpu_bw2_b   = tiled ? arr_bw2_b[bl] : gpu_bw2_b_single;
        wubumm_vk_buf_t *gpu_s1      = tiled ? arr_s1[bl] : gpu_s1_single;
        wubumm_vk_buf_t *gpu_s2      = tiled ? arr_s2[bl] : gpu_s2_single;
        wubumm_vk_buf_t *gpu_n1_w    = tiled ? arr_n1_w[bl] : gpu_n1_w_single;
        wubumm_vk_buf_t *gpu_n2_w    = tiled ? arr_n2_w[bl] : gpu_n2_w_single;
        /* Global ids for every layer. This checkpoint is ViT3DDecoder (source_config.vit_decoder_kwargs,
         * num_layers 36, no noncausal/window/block keys), whose _token_ids() is create_token_ids over the whole
         * (T,H,W) extent with one rotary table for all layers. The modular window-local ids belong to the
         * NonCausalViT3DDecoder ("Sol-H3-VAE") class, a DIFFERENT decoder that our file does not contain.
         * Measured both ways on the same take: 0.7105 (windowed ids) vs 0.7083 (global ids) -- the ids are not the
         * variable. Kept global to match the reference class that actually matches this checkpoint. */
        const int rp = 0;
        float *lrope_cos = rp ? rope2_cos : rope_cos, *lrope_sin = rp ? rope2_sin : rope_sin;
        wubumm_vk_buf_t *g_lrope_cos = rp ? gpu_rope2_cos : gpu_rope_cos;
        wubumm_vk_buf_t *g_lrope_sin = rp ? gpu_rope2_sin : gpu_rope_sin;
        QueryPerformanceCounter(&bs);

        /* Upload block weights */
        LARGE_INTEGER t_up0, t_up1, t_cmp0;
        wubumm_vk_record_begin(vk);
        QueryPerformanceCounter(&t_up0);
        if (!tiled) {
        if (!f16qkv) wubumm_vk_buf_upload(vk,gpu_bqkv_w,w->bqkv_w[bl],wqkv_sz);
        if (f16qkv) {
            if (w->bqkv_wh[bl]) wubumm_vk_buf_upload(vk,gpu_bqkv_wh,(void*)w->bqkv_wh[bl],nqkv_w*2);
            else { unsigned short *ph = malloc(nqkv_w*2);
                   if (ph) { pack_half(w->bqkv_w[bl], nqkv_w, ph); wubumm_vk_buf_upload(vk,gpu_bqkv_wh,ph,nqkv_w*2); free(ph); } }
        }
        wubumm_vk_buf_upload(vk,gpu_bqkv_b,w->bqkv_b[bl],3*VAE_HIDDEN*sizeof(float));
        /* Always keep the f32 copy filled: the out-proj GEMM still consumes gpu_bout_w. Uploading only the
         * half buffer while the f32 path reads it produced cos 0.960178 (garbage weights), which is how this
         * was found. The f16 out-proj GEMM is NOT wired yet -- only qkv is (verified cos 0.999992). */
        wubumm_vk_buf_upload(vk,gpu_bout_w,w->bout_w[bl],wout_sz);
        if (f16out && w->bout_wh[bl]) wubumm_vk_buf_upload(vk,gpu_bout_wh,(void*)w->bout_wh[bl],nout_w*2);
        wubumm_vk_buf_upload(vk,gpu_bout_b,w->bout_b[bl],VAE_HIDDEN*sizeof(float));
        if (!f16ff || vae_cmat) wubumm_vk_buf_upload(vk,gpu_bw1_w,w->bw1_w[bl],ww1_sz);
        if (f16ff || vae_cmat) wubumm_vk_buf_upload(vk,gpu_bw1_wh,(const void*)w->bw1_wh[bl],(size_t)VAE_FF_OUT*VAE_HIDDEN*2);
        wubumm_vk_buf_upload(vk,gpu_bw1_b,w->bw1_b[bl],VAE_FF_OUT*sizeof(float));
        if (!f16ff || vae_cmat) wubumm_vk_buf_upload(vk,gpu_bw2_w,w->bw2_w[bl],ww2_sz);
        if (f16ff || vae_cmat) wubumm_vk_buf_upload(vk,gpu_bw2_wh,(const void*)w->bw2_wh[bl],(size_t)VAE_HIDDEN*VAE_FF_HID*2);
        wubumm_vk_buf_upload(vk,gpu_bw2_b,w->bw2_b[bl],VAE_HIDDEN*sizeof(float));
        if (bl==0 && getenv("H3_DBG_ATTN")) {
            double s1=0, s2=0;
            for (int z=0; z<VAE_HIDDEN; z++) { s1+=(double)w->scale1[bl][z]*w->scale1[bl][z]; s2+=(double)w->scale2[bl][z]*w->scale2[bl][z]; }
            fprintf(stderr,"SCALE1 rms %.6f first %.6f  SCALE2 rms %.6f\n",
                    sqrt(s1/(double)VAE_HIDDEN), w->scale1[bl][0], sqrt(s2/(double)VAE_HIDDEN));
        }
        wubumm_vk_buf_upload(vk,gpu_s1,w->scale1[bl],VAE_HIDDEN*sizeof(float));
        wubumm_vk_buf_upload(vk,gpu_s2,w->scale2[bl],VAE_HIDDEN*sizeof(float));
        wubumm_vk_buf_upload(vk,gpu_n1_w,w->bn1[bl],VAE_HIDDEN*sizeof(float));
        wubumm_vk_buf_upload(vk,gpu_n2_w,w->bn2[bl],VAE_HIDDEN*sizeof(float));
        } /* legacy per-block uploads (global mode only; tiled uses persistent arrays) */

        QueryPerformanceCounter(&t_up1);
        double ms_up = 1000.0*(double)(t_up1.QuadPart-t_up0.QuadPart)/(double)freq.QuadPart;
        QueryPerformanceCounter(&t_cmp0);

        if (bl==0 && getenv("H3_DUMP_X0")) {
            wubumm_vk_wait(vk);
            wubumm_vk_buf_download(vk, gpu_x, cpu, x_bytes);
            FILE *fx = fopen("build/c11_x0.bin", "wb");
            if (fx) { fwrite(cpu, 4, (size_t)seq_full*VAE_HIDDEN, fx); fclose(fx); }
        }
        /* RMSNorm 1 on GPU (3-buffer) */
        { uint32_t p[]={(uint32_t)seq_full,(uint32_t)VAE_HIDDEN,0};
          wubumm_vk_buf_t *b[]={gpu_x,gpu_n1_w,gpu_norm1};
          wubumm_vk_dispatch(vk,SHADER_RMSNORM3,b,3,p,3,seq_full,1,1); }

        LARGE_INTEGER qs; QueryPerformanceCounter(&qs);
        /* QKV GEMM -- f16 storage with f32 accumulate when H3_F16QKV=1 (measured 1.72x at K=2048) */
        { uint32_t p[]={(uint32_t)seq_full,(uint32_t)(3*VAE_HIDDEN),(uint32_t)VAE_HIDDEN,0,0,0};
          if (f16qkv && gpu_bqkv_wh && gpu_norm1_h && g_sh_gemm_f16 >= 0) {
             uint32_t pc[1] = { (uint32_t)((size_t)seq_full*VAE_HIDDEN) };
             wubumm_vk_buf_t *bc[2] = { gpu_norm1, gpu_norm1_h };
             wubumm_vk_dispatch(vk, g_sh_cast, bc, 2, pc, 1, (uint32_t)(((size_t)seq_full*VAE_HIDDEN+255)/256), 1, 1);
             if (tiled) {
                 int rq = wubumm_vk_gemm_coopmat_v6(vk, gpu_qkv, gpu_norm1_h, gpu_bqkv_wh, padM, (uint32_t)(3*VAE_HIDDEN), (uint32_t)VAE_HIDDEN);
                 if (rq != 0) { fprintf(stderr, "VAE-CMAT qkv failed (%d)\n", rq); return 1; }
             } else {
                 wubumm_vk_buf_t *b16[]={gpu_norm1_h,gpu_bqkv_wh,gpu_qkv};
                 wubumm_vk_dispatch(vk, g_sh_gemm_f16, b16, 3, p, 6,
                                    (uint32_t)((3*VAE_HIDDEN+63)/64), (uint32_t)((seq_full+63)/64), 1);
             }
          } else {
             wubumm_vk_buf_t *b[]={gpu_norm1,gpu_bqkv_w,gpu_qkv};
             vae_gemm(vk,b,p);
          } }

        /* Bias add on GPU */
        { uint32_t p[]={(uint32_t)seq_full*3*VAE_HIDDEN,(uint32_t)(3*VAE_HIDDEN),0,0};
          wubumm_vk_buf_t *b[]={gpu_qkv,gpu_bqkv_b,gpu_qkv};
          wubumm_vk_dispatch(vk,SHADER_ADD_BIAS,b,3,p,4,(seq_full*3*VAE_HIDDEN+255)/256,1,1); }

        /* Deinterleave + RoPE + QK norm on CPU.
         * The wait is REQUIRED: without it this download reads a buffer the QKV GEMM and bias-add have not
         * finished writing, so Q/K/V upload as zeros, attention produces zeros, and the block degenerates
         * to x + out_proj(0). That was the whole reason block 0 sat at cos 0.9438 with a LARGER rms than
         * the reference instead of matching it. */
        /* H3_GPU_QKV=1: deinterleave + per-head RMSNorm + rope run on the GPU, so nothing needs the GEMM's
         * results on the host and the block stays inside ONE record batch. That removes 88 MB of PCIe, ~20 ms
         * of CPU, and the ~34 ms of record_flush overhead the split profile exposed. */
        if ((tiled || getenv("H3_GPU_QKV")) && SHADER_QKV_POST >= 0) {
            union { float f; unsigned u; } e5; e5.f = 1e-5f;
            uint32_t pq[6] = { (uint32_t)seq_full, (uint32_t)VAE_HIDDEN, (uint32_t)VAE_HEADS,
                               (uint32_t)VAE_HEAD_DIM, (uint32_t)VAE_ROPE_DIM, e5.u };
            wubumm_vk_buf_t *bq[6] = { gpu_qkv, gpu_q, gpu_k, gpu_v, g_lrope_cos, g_lrope_sin };
            wubumm_vk_dispatch(vk, SHADER_QKV_POST, bq, 6, pq, 6, (uint32_t)seq_full, (uint32_t)VAE_HEADS, 1);
        } else {
            wubumm_vk_record_flush(vk);   /* qkv readback needs the GEMM results */
            LARGE_INTEGER tq0,tq1,tq2; QueryPerformanceCounter(&tq0);
            wubumm_vk_wait(vk);
            wubumm_vk_buf_download(vk,gpu_qkv,cpu,qkv_bytes);
            LARGE_INTEGER td1,td2,td3; QueryPerformanceCounter(&td1);
            size_t HD=(size_t)VAE_HEADS*VAE_HEAD_DIM;
            /* Use separate buffers for q,k,v */
            float *cq=malloc(hd_bytes),*ck=malloc(hd_bytes),*cv=malloc(hd_bytes);
            deinterleave_qkv(cpu,cq,ck,cv,seq_full,VAE_HEADS,VAE_HEAD_DIM);
            QueryPerformanceCounter(&td2);
            apply_rope_qk_norm(cq,seq_full,VAE_HEADS,VAE_HEAD_DIM,lrope_cos,lrope_sin,VAE_ROPE_DIM);
            apply_rope_qk_norm(ck,seq_full,VAE_HEADS,VAE_HEAD_DIM,lrope_cos,lrope_sin,VAE_ROPE_DIM);
    QueryPerformanceCounter(&td3);
            wubumm_vk_buf_upload(vk,gpu_q,cq,hd_bytes);
            wubumm_vk_buf_upload(vk,gpu_k,ck,hd_bytes);
            wubumm_vk_buf_upload(vk,gpu_v,cv,hd_bytes);
            QueryPerformanceCounter(&tq1);
            if (getenv("H3_DBG_ATTN")) {
                size_t nq = hd_bytes/4; double sq=0, sk=0, sv=0;
                for (size_t z=0; z<nq; z++) { sq+=(double)cq[z]*cq[z]; sk+=(double)ck[z]*ck[z]; sv+=(double)cv[z]*cv[z]; }
                fprintf(stderr,"QKV rms q=%.6f k=%.6f v=%.6f\n",
                        sqrt(sq/(double)nq), sqrt(sk/(double)nq), sqrt(sv/(double)nq));
            }
            /* H3_DUMP_QKV: persist the post-rope q/k/v of block 0 so the reference q/k can be reconstructed
             * offline (from ref_x0 + to_qkv weights + rope table) without needing another GPU run. */
            if (bl==0 && getenv("H3_DUMP_QKV")) {
                struct { const char *p; const float *d; } dmp[] = {
                    {"build/c11_q0.bin", cq}, {"build/c11_k0.bin", ck}, {"build/c11_v0.bin", cv} };
                for (int m=0;m<3;m++) { FILE *fq=fopen(dmp[m].p,"wb");
                    if (fq) { fwrite(dmp[m].d,4,(size_t)hd_bytes/4,fq); fclose(fq); } }
                fprintf(stderr,"QKV dumped: q0 k0 v0 (%zu floats each)\n", hd_bytes/4);
            }
            QueryPerformanceCounter(&tq2);
            if (getenv("H3_PROF") && bl==0) {
                double f=(double)freq.QuadPart;
                fprintf(stderr,"PROF gpu %.1f | dl %.1f | deint %.1f | rope+norm %.1f | up %.1f ms\n",
                        1000.0*(double)(tq0.QuadPart-qs.QuadPart)/f,
                        1000.0*(double)(td1.QuadPart-tq0.QuadPart)/f,
                        1000.0*(double)(td2.QuadPart-td1.QuadPart)/f,
                        1000.0*(double)(td3.QuadPart-td2.QuadPart)/f,
                        1000.0*(double)(tq1.QuadPart-td3.QuadPart)/f);
            }
            free(cq);free(ck);free(cv);
        }

        LARGE_INTEGER pa,pb,pc,pd; QueryPerformanceCounter(&pa);
        wubumm_vk_record_begin(vk);
        /* GPU Attention */
        { uint32_t p[]={0,(uint32_t)seq_full,(uint32_t)VAE_HEADS,(uint32_t)VAE_HEAD_DIM,
                         (uint32_t)(VAE_HEADS*VAE_HEAD_DIM),(uint32_t)seq_full};
          /* H3_ATTN_OUT_TMP routes the attention output to a known-good scratch buffer so we can tell
           * "binding 3 never receives b[3]" apart from "the shader writes nothing anywhere". */
          wubumm_vk_buf_t *attn_out = getenv("H3_ATTN_OUT_TMP") ? gpu_tmp : gpu_attn;
          if (attn_gemm && g_sh_repack >= 0 && g_sh_transpose_k >= 0 && g_sh_softmax_rows >= 0 && g_sh_gemm >= 0) {
              h3_attn_gemm_block(vk, gpu_q, gpu_k, gpu_v, attn_out,
                                 gpu_qh, gpu_kh, gpu_vh, gpu_vt, gpu_sc, gpu_pr, gpu_oh,
                                 seq_full, (uint32_t)(VAE_HEADS*VAE_HEAD_DIM), VAE_HEADS, VAE_HEAD_DIM);
          } else {
          wubumm_vk_buf_t *b[]={gpu_q,gpu_k,gpu_v,attn_out};
          int arc = wubumm_vk_dispatch(vk,SHADER_VAE_ATTN_GPU,b,4,p,6,seq_full,VAE_HEADS,1);
          if (getenv("H3_DBG_ATTN"))
              fprintf(stderr,"ATTN bl=%d id=%d rc=%d groups=(%u,%u,1) out=%s\n",bl,SHADER_VAE_ATTN_GPU,arc,seq_full,VAE_HEADS,attn_out==gpu_attn?"gpu_attn":"gpu_tmp");
          }   /* close the bespoke-attention branch BEFORE the dump: inside it, the GEMM path never
               * reached the dump and the comparison silently used the previous run's stale file. */
          if (bl==0 && getenv("H3_DUMP_ATTN")) {
              /* record mode means the dispatch is RECORDED, not submitted: without a flush the download
               * reads a buffer that has never run, i.e. zeros. That is exactly what this dump returned
               * (rms 0.000000 for both paths) until the flush was added. */
              wubumm_vk_record_flush(vk);
              FILE *fa = fopen("build/c11_attn0.bin", "wb");
              wubumm_vk_wait(vk);
              if (fa) { wubumm_vk_buf_download(vk, attn_out, cpu, (size_t)seq_full*VAE_HIDDEN*sizeof(float));
                        fwrite(cpu, 4, (size_t)seq_full*VAE_HIDDEN, fa); fclose(fa); }
          } }

        if (getenv("H3_SPLIT")) { wubumm_vk_record_flush(vk); wubumm_vk_record_begin(vk); }
        QueryPerformanceCounter(&pb);
        /* Output proj */
        { uint32_t p[]={(uint32_t)seq_full,(uint32_t)VAE_HIDDEN,(uint32_t)VAE_HIDDEN,0,0,0};
          if (f16out && w->bout_wh[bl] && gpu_bout_wh && gpu_attn_h && g_sh_gemm_f16 >= 0 && g_sh_cast >= 0) {
             uint32_t pc[1] = { (uint32_t)((size_t)seq_full*VAE_HIDDEN) };
             wubumm_vk_buf_t *bc[2] = { gpu_attn, gpu_attn_h };
             wubumm_vk_dispatch(vk, g_sh_cast, bc, 2, pc, 1,
                                (uint32_t)(((size_t)seq_full*VAE_HIDDEN+255)/256), 1, 1);
             if (tiled) {
                 int ro = wubumm_vk_gemm_coopmat_v6(vk, gpu_tmp, gpu_attn_h, gpu_bout_wh, padM, (uint32_t)VAE_HIDDEN, (uint32_t)VAE_HIDDEN);
                 if (ro != 0) { fprintf(stderr, "VAE-CMAT outproj failed (%d)\n", ro); return 1; }
             } else {
                 wubumm_vk_buf_t *b16[]={gpu_attn_h,gpu_bout_wh,gpu_tmp};
                 wubumm_vk_dispatch(vk, g_sh_gemm_f16, b16, 3, p, 6,
                                    (uint32_t)((VAE_HIDDEN+63)/64), (uint32_t)((seq_full+63)/64), 1);
             }
          } else {
             wubumm_vk_buf_t *b[]={gpu_attn,gpu_bout_w,gpu_tmp};
             vae_gemm(vk,b,p);
          } }
        if (bl==0 && getenv("H3_DUMP_ATTN")) {
            wubumm_vk_record_flush(vk);   /* recorded-but-unsubmitted reads back stale bytes */
            wubumm_vk_wait(vk);
            wubumm_vk_buf_download(vk, gpu_tmp, cpu, (size_t)seq_full*VAE_HIDDEN*sizeof(float));
            double s=0; size_t n=(size_t)seq_full*VAE_HIDDEN;
            for (size_t z=0; z<n; z++) s+=(double)cpu[z]*cpu[z];
            fprintf(stderr,"OUTPROJ rms %.6f\n", sqrt(s/(double)n));
            FILE *fo=fopen("build/c11_outproj0.bin","wb");
            if (fo) { fwrite(cpu,4,n,fo); fclose(fo); }
        }

        /* Bias add */
        { uint32_t p[]={(uint32_t)seq_full*VAE_HIDDEN,(uint32_t)VAE_HIDDEN,0,0};
          wubumm_vk_buf_t *b[]={gpu_tmp,gpu_bout_b,gpu_tmp};
          wubumm_vk_dispatch(vk,SHADER_ADD_BIAS,b,3,p,4,(seq_full*VAE_HIDDEN+255)/256,1,1); }

        /* Scale + residual on GPU */
        { uint32_t p[]={(uint32_t)seq_full*VAE_HIDDEN,(uint32_t)VAE_HIDDEN,0,0};
          wubumm_vk_buf_t *b[]={gpu_x,gpu_s1,gpu_tmp};
          wubumm_vk_dispatch(vk,SHADER_SCALE_RESIDUAL,b,3,p,4,(seq_full*VAE_HIDDEN+255)/256,1,1); }

        /* RMSNorm 2 on GPU */
        { uint32_t p[]={(uint32_t)seq_full,(uint32_t)VAE_HIDDEN,0};
          wubumm_vk_buf_t *b[]={gpu_x,gpu_n2_w,gpu_norm2};
          wubumm_vk_dispatch(vk,SHADER_RMSNORM3,b,3,p,3,seq_full,1,1); }

        /* FFN w1 -- TWO gemms, because the swiglu kernel wants gate and up as CONTIGUOUS blocks
         * (gate[gid], up[gid] with gid running over seq*FF) while this GEMM writes per-token rows
         * [gate(FF)|up(FF)]. Passing one global offset per half (what this code used to do) scrambled
         * tokens: token i's gate was read from token (i/2)'s row. Verified offline: the reference FF is
         * value*SiLU(gate) and reconstructing it in numpy reaches cos 0.999998 against ref_block0, while the
         * row-interleaved read scored 0.971. */
        { size_t ffsz = vae_cmat ? (size_t)padM*VAE_FF_HID*sizeof(float) : (size_t)seq_full*VAE_FF_HID*sizeof(float);
          wubumm_vk_buf_t gate_v={.buffer=gpu_ff1->buffer,.memory=gpu_ff1->memory,.size=ffsz,.alloc=gpu_ff1->alloc,.mapped=gpu_ff1->mapped,.offset=0};
          wubumm_vk_buf_t up_v  ={.buffer=gpu_ff1->buffer,.memory=gpu_ff1->memory,.size=ffsz,.alloc=gpu_ff1->alloc,.mapped=gpu_ff1->mapped,.offset=ffsz};
          /* f32 gate/up weight views are built lazily in the fallback below: gpu_bw1_w is
             NULL in tiled mode (persistent fp16 arrays), dereferencing it here segfaulted. */
          uint32_t p1[]={(uint32_t)seq_full,(uint32_t)VAE_FF_HID,(uint32_t)VAE_HIDDEN,0,0,0};
          int ff_done = 0;
          if (vae_cmat && gpu_bw1_wh && gpu_norm2_h) {
              /* Coopmat FFN w1: f16 activations (cast once) x f16 weights straight from the
                 checkpoint upload, f32 accumulate/output. Pad rows zeroed (UB otherwise). */
              wubumm_vk_f32_to_f16(vk, gpu_norm2_h, gpu_norm2, (uint32_t)((size_t)seq_full*VAE_HIDDEN));
              if (padM > (uint32_t)seq_full) {
                  wubumm_vk_buf_t xt = *gpu_norm2_h;
                  xt.offset += (uint32_t)((size_t)seq_full * VAE_HIDDEN * sizeof(uint16_t));
                  wubumm_vk_buf_zero(vk, &xt, (size_t)(padM - (uint32_t)seq_full) * VAE_HIDDEN * sizeof(uint16_t));
              }
              wubumm_vk_buf_t wgate_h = *gpu_bw1_wh;
              wgate_h.offset = 0; wgate_h.size = (size_t)VAE_FF_HID*VAE_HIDDEN*2;
              wubumm_vk_buf_t wup_h = *gpu_bw1_wh;
              wup_h.offset = (uint32_t)((size_t)VAE_FF_HID*VAE_HIDDEN*2); wup_h.size = wgate_h.size;
              int r1 = wubumm_vk_gemm_coopmat_v6(vk, &gate_v, gpu_norm2_h, &wgate_h, padM, (uint32_t)VAE_FF_HID, (uint32_t)VAE_HIDDEN);
              int r2 = wubumm_vk_gemm_coopmat_v6(vk, &up_v, gpu_norm2_h, &wup_h, padM, (uint32_t)VAE_FF_HID, (uint32_t)VAE_HIDDEN);
              if (r1 == 0 && r2 == 0) ff_done = 1;
              else { fprintf(stderr, "VAE-CMAT w1 failed (%d/%d) - f32 fallback\n", r1, r2); if (tiled) return 1; }
          }
          if (!ff_done) {
              size_t wsz=(size_t)VAE_FF_HID*VAE_HIDDEN*sizeof(float);
              wubumm_vk_buf_t wgate ={.buffer=gpu_bw1_w->buffer,.memory=gpu_bw1_w->memory,.size=wsz,.alloc=gpu_bw1_w->alloc,.mapped=gpu_bw1_w->mapped,.offset=0};
              wubumm_vk_buf_t wup   ={.buffer=gpu_bw1_w->buffer,.memory=gpu_bw1_w->memory,.size=wsz,.alloc=gpu_bw1_w->alloc,.mapped=gpu_bw1_w->mapped,.offset=wsz};
              wubumm_vk_buf_t *b1[]={gpu_norm2,&wgate,&gate_v};
              vae_gemm(vk,b1,p1);
              wubumm_vk_buf_t *b2[]={gpu_norm2,&wup,&up_v};
              vae_gemm(vk,b2,p1);
          }
          /* Completion point before the bias/swiglu consumers: the batched single-submit
             path races on fast coopmat dispatches in this pipeline (vk2.c batch notes:
             stable maxdiff 57 batched vs 6e-5 per-dispatch). The long f32 GEMMs hid it;
             coopmat exposed it (swiglu cos 0.006 in-session, 0.99999998 split). */
          if (vae_cmat && ff_done && !tiled) { wubumm_vk_record_flush(vk); wubumm_vk_record_begin(vk); }
          /* biases for the two halves */
          size_t bsz=(size_t)VAE_FF_HID*sizeof(float);
          wubumm_vk_buf_t bgate={.buffer=gpu_bw1_b->buffer,.memory=gpu_bw1_b->memory,.size=bsz,.alloc=gpu_bw1_b->alloc,.mapped=gpu_bw1_b->mapped,.offset=0};
          wubumm_vk_buf_t bup  ={.buffer=gpu_bw1_b->buffer,.memory=gpu_bw1_b->memory,.size=bsz,.alloc=gpu_bw1_b->alloc,.mapped=gpu_bw1_b->mapped,.offset=bsz};
          uint32_t pb[]={(uint32_t)seq_full*VAE_FF_HID,(uint32_t)VAE_FF_HID,0,0};
          { wubumm_vk_buf_t *bb[]={&gate_v,&bgate,&gate_v};
            wubumm_vk_dispatch(vk,SHADER_ADD_BIAS,bb,3,pb,4,(seq_full*VAE_FF_HID+255)/256,1,1); }
          { wubumm_vk_buf_t *bb[]={&up_v,&bup,&up_v};
            wubumm_vk_dispatch(vk,SHADER_ADD_BIAS,bb,3,pb,4,(seq_full*VAE_FF_HID+255)/256,1,1); }
          uint32_t ps[]={(uint32_t)(seq_full*VAE_FF_HID),0,0,0};
          wubumm_vk_buf_t *bs[]={&gate_v,&up_v,gpu_ff2};
          wubumm_vk_dispatch(vk,SHADER_SWIGLU,bs,3,ps,4,(seq_full*VAE_FF_HID+255)/256,1,1);
          if (bl==0 && getenv("H3_DUMP_FF")) {
              size_t ffb=(size_t)seq_full*VAE_FF_HID*sizeof(float);
              void *tmp2=malloc(ffb);   /* cpu is only x_bytes; the swiglu output is 4x larger */
              if (tmp2) {
                  wubumm_vk_wait(vk);
                  wubumm_vk_buf_download(vk,gpu_ff2,tmp2,ffb);
                  FILE *fs2=fopen("build/c11_swiglu0.bin","wb");
                  if (fs2) { fwrite(tmp2,4,(size_t)seq_full*VAE_FF_HID,fs2); fclose(fs2); }
                  free(tmp2);
              }
          } }

        if (getenv("H3_SPLIT")) { wubumm_vk_record_flush(vk); wubumm_vk_record_begin(vk); }
        QueryPerformanceCounter(&pc);
        /* FFN w2 */
        { uint32_t p[]={(uint32_t)seq_full,(uint32_t)VAE_HIDDEN,(uint32_t)VAE_FF_HID,0,0,0};
          int w2_done = 0;
          if (vae_cmat && gpu_bw2_wh && gpu_ff2_h) {
              wubumm_vk_f32_to_f16(vk, gpu_ff2_h, gpu_ff2, (uint32_t)((size_t)seq_full*VAE_FF_HID));
              if (padM > (uint32_t)seq_full) {
                  wubumm_vk_buf_t xt = *gpu_ff2_h;
                  xt.offset += (uint32_t)((size_t)seq_full * VAE_FF_HID * sizeof(uint16_t));
                  wubumm_vk_buf_zero(vk, &xt, (size_t)(padM - (uint32_t)seq_full) * VAE_FF_HID * sizeof(uint16_t));
              }
              int r = wubumm_vk_gemm_coopmat_v6(vk, gpu_tmp, gpu_ff2_h, gpu_bw2_wh, padM, (uint32_t)VAE_HIDDEN, (uint32_t)VAE_FF_HID);
              if (r == 0) w2_done = 1;
              else { fprintf(stderr, "VAE-CMAT w2 failed (%d) - f32 fallback\n", r); if (tiled) return 1; }
          }
          if (!w2_done) {
              wubumm_vk_buf_t *b[]={gpu_ff2,gpu_bw2_w,gpu_tmp};
              vae_gemm(vk,b,p);
          }
          /* Same completion point before bias/residual consumers (see w1 note). */
          if (vae_cmat && w2_done && !tiled) { wubumm_vk_record_flush(vk); wubumm_vk_record_begin(vk); } }

        /* Bias add */
        { uint32_t p[]={(uint32_t)seq_full*VAE_HIDDEN,(uint32_t)VAE_HIDDEN,0,0};
          wubumm_vk_buf_t *b[]={gpu_tmp,gpu_bw2_b,gpu_tmp};
          wubumm_vk_dispatch(vk,SHADER_ADD_BIAS,b,3,p,4,(seq_full*VAE_HIDDEN+255)/256,1,1); }

        /* Scale + residual on GPU */
        { uint32_t p[]={(uint32_t)seq_full*VAE_HIDDEN,(uint32_t)VAE_HIDDEN,0,0};
          wubumm_vk_buf_t *b[]={gpu_x,gpu_s2,gpu_tmp};
          wubumm_vk_dispatch(vk,SHADER_SCALE_RESIDUAL,b,3,p,4,(seq_full*VAE_HIDDEN+255)/256,1,1); }

        wubumm_vk_record_flush(vk);
        /* Stage 3 of the parity ladder: the residual stream after block 0. Downloaded here because the flush
         * above is the first point where gpu_x holds this block's finished output. */
        if (bl==0 && getenv("H3_DUMP_B0")) {
            float *dbg=malloc(x_bytes);
            wubumm_vk_buf_download(vk,gpu_x,dbg,x_bytes);
            FILE *fb=fopen("build/stage_b0_c11.bin","wb");
            if (fb){ fwrite(dbg,4,(size_t)seq_full*VAE_HIDDEN,fb); fclose(fb); }
            free(dbg);
            fprintf(stderr,"  STAGE dump: block0");
            fputc(10, stderr); fflush(stderr);
        }
        QueryPerformanceCounter(&pd);
        if (bl==0 && getenv("H3_PROF")) {
            double ff=(double)freq.QuadPart;
            fprintf(stderr,"PHASE attn %.1f | outproj %.1f | ff1 %.1f | tail %.1f ms\n",
                    1000.0*(double)(pb.QuadPart-pa.QuadPart)/ff,
                    1000.0*(double)(pc.QuadPart-pb.QuadPart)/ff,
                    1000.0*(double)(pd.QuadPart-pc.QuadPart)/ff,
                    0.0);
        }
        /* Reset after EVERY block, not every 10th. The pool holds per-block temporaries and nothing
         * survives a block boundary, but at 448x256 the 10-block window was cheap enough that the
         * accumulation hid: at 6,006 patches the same window measured 24.9 s, 97.4 s, 246.8 s on
         * consecutive blocks as VRAM filled, turning a 15 s decode into 15 minutes. */
        wubumm_vk_reset_pool_no_wait(vk);
        /* Stage dump for 1:1 bisection against build/ref_block*.npy. */
        if (getenv("H3_DUMP_BLOCKS")) {
            char dp[256];
            snprintf(dp, sizeof dp, "build/c11_block%d.bin", bl);
            FILE *fb = fopen(dp, "wb");
            wubumm_vk_wait(vk);
            if (fb) { wubumm_vk_buf_download(vk, gpu_x, cpu, x_bytes); fwrite(cpu, 4, (size_t)seq_full*VAE_HIDDEN, fb); fclose(fb); }
        }

        QueryPerformanceCounter(&be);
        double bt=(double)(be.QuadPart-bs.QuadPart)/(double)freq.QuadPart;
        total+=bt;
        LARGE_INTEGER t_end; QueryPerformanceCounter(&t_end);
        double ms_cmp = 1000.0*(double)(t_end.QuadPart-t_cmp0.QuadPart)/(double)freq.QuadPart;
        if (chunk==0 && tyi==0 && txi==0) fprintf(stderr,"  Block %d/%d: %.3f s  (weights %.1f ms, compute %.1f ms)\n",
                bl+1,num_blocks,bt,ms_up,ms_cmp); fflush(stderr);
    }
    /* (per-block times print on the first tile only; driver reports totals at the end) */

    /* Final norm_out + proj_out.
     *
     * norm_out is a LAYER norm, not an RMS norm. Authority: ComfyUI comfy/ldm/minimax/vae.py:400
     *     self.norm_out = ops.LayerNorm(dim, elementwise_affine=True, eps=eps)
     * while the block norms at :355/:358 are ops.RMSNorm. This code did the RMS form (no mean
     * subtraction), which leaves a per-token constant offset; after proj_out that offset becomes a
     * constant per 16x16 patch, which is precisely the tile mosaic seen in the decoded frames. */
    size_t live_xb=(size_t)seq_full*VAE_HIDDEN*sizeof(float);
    wubumm_vk_buf_download(vk,gpu_x,cpu,live_xb);
    for (int s=0;s<seq_full;s++){
        float *r=cpu+s*VAE_HIDDEN;
        double sum=0.0;
        for(int i=0;i<VAE_HIDDEN;i++) sum+=(double)r[i];
        float mean=(float)(sum/(double)VAE_HIDDEN);
        double vsum=0.0;
        for(int i=0;i<VAE_HIDDEN;i++){ double dv=(double)r[i]-mean; vsum+=dv*dv; }
        float sc=(float)(1.0/sqrt(vsum/(double)VAE_HIDDEN + 1e-5));  /* vae.py:400 LayerNorm eps */
        for(int i=0;i<VAE_HIDDEN;i++) r[i]=((float)((double)r[i]-mean))*sc*w->norm_out_w[i];
    }
    for(int i=0;i<seq_full;i++)for(int j=0;j<VAE_HIDDEN;j++)cpu[i*VAE_HIDDEN+j]+=w->norm_out_b[j];
    wubumm_vk_buf_upload(vk,gpu_norm1,cpu,live_xb);

    static wubumm_vk_buf_t *gpu_out = NULL;
    if (!gpu_out) gpu_out = wubumm_vk_buf_create(vk, tiled_pre ? (size_t)seq_alloc*VAE_OUT*sizeof(float) : out_bytes, 0);
    { uint32_t p[]={(uint32_t)seq_full,(uint32_t)VAE_OUT,(uint32_t)VAE_HIDDEN,0,0,0};
      wubumm_vk_buf_t *b[]={gpu_norm1,gpu_pow,gpu_out};
      vae_gemm(vk,b,p); }

    if (!output) output = malloc(out_bytes);
    wubumm_vk_buf_download(vk,gpu_out,output,(size_t)seq_full*VAE_OUT*sizeof(float));
    for(int i=0;i<seq_full*VAE_OUT;i++) output[i]+=w->proj_out_b[i%VAE_OUT];

    if (tiled) {
        /* Unpatchify tile tokens into the chunk canvas with separable overlap ramps.
         * Ramp arrays sized from the actual tile extent (no fixed cap). */
        float *wy = malloc((size_t)th_px * sizeof(float));
        float *wx = malloc((size_t)tw_px * sizeof(float));
        if (!wy || !wx) { fprintf(stderr, "VAE tile: ramp alloc failed (%dx%d px)\n", th_px, tw_px); free(wy); free(wx); return 1; }
        int ov_py = tyi > 0 ? ytiles[tyi-1].overlap : 0;
        int ov_ny = ytiles[tyi].overlap;
        int ov_px = txi > 0 ? xtiles[txi-1].overlap : 0;
        int ov_nx = xtiles[txi].overlap;
        for (int p = 0; p < th_px; p++)
            wy[p] = (ov_py > 0 && p < ov_py) ? (float)p/(float)ov_py
                  : (ov_ny > 0 && p >= th_px-ov_ny) ? 1.0f - (float)(p-(th_px-ov_ny))/(float)ov_ny : 1.0f;
        for (int p = 0; p < tw_px; p++)
            wx[p] = (ov_px > 0 && p < ov_px) ? (float)p/(float)ov_px
                  : (ov_nx > 0 && p >= tw_px-ov_nx) ? 1.0f - (float)(p-(tw_px-ov_nx))/(float)ov_nx : 1.0f;
        int Fclip = clip_tn*4;
        for (int tt = 0; tt < clip_tn; tt++)
          for (int hh = 0; hh < th; hh++)
            for (int ww = 0; ww < tw; ww++) {
                const float *tok = output + ((size_t)(tt*th+hh)*tw+ww)*VAE_OUT;
                for (int c = 0; c < 3; c++)
                  for (int st = 0; st < 4; st++)
                    for (int ph2 = 0; ph2 < 16; ph2++) {
                        int py = ytiles[tyi].start + hh*16 + ph2;
                        float wrow = wy[hh*16+ph2];
                        const float *srcrow = tok + ((c*4+st)*256 + ph2*16);
                        float *dstrow = canvas + (((size_t)c*Fclip + (tt*4+st))*PH + py)*PW + xtiles[txi].start + ww*16;
                        float *wrowp = wcanvas + (((size_t)c*Fclip + (tt*4+st))*PH + py)*PW + xtiles[txi].start + ww*16;
                        for (int pw2 = 0; pw2 < 16; pw2++) {
                            float wgt = wrow * wx[ww*16+pw2];
                            dstrow[pw2] += wgt * srcrow[pw2];
                            wrowp[pw2] += wgt;
                        }
                    }
            }
        free(wy); free(wx);
    }
        } /* txi */
        } /* tyi */
        if (tiled) {
            for (size_t i = 0; i < canvas_elems; i++) if (wcanvas[i] > 0) canvas[i] /= wcanvas[i];
            /* Temporal segment writes for this chunk (reference decode_temporal). */
            static const float PIX_MEAN[3] = {0.485f, 0.456f, 0.406f};
            static const float PIX_STD[3] = {0.229f, 0.224f, 0.225f};
            int Fclip = clip_tn*4;
            for (int si = 0; si < nseg; si++) {
                h3v_seg_t *sg = &segs[si];
                if (sg->chunk != chunk) continue;
                int nfr = sg->raw_f1 - sg->raw_f0;
                if (sg->is_overlap) {
                    pending_n = nfr;
                    for (int c = 0; c < 3; c++)
                        memcpy(pending + (size_t)c*H3V_FRAME_OVERLAP*PH*PW,
                               canvas + (((size_t)c*Fclip + sg->raw_f0)*PH)*PW,
                               (size_t)nfr*PH*PW*sizeof(float));
                    continue;
                }
                for (int f = 0; f < nfr; f++) {
                    int sf = sg->raw_f0 + f;
                    /* Frames past total_frames are the padded-tail duplicates the reference
                       discards (h3v_temporal_pad_frames): the plan counts them out of the total
                       but segments still enumerate them. Skip loudly-counted, never write. */
                    if (seg_global >= total_frames) { pad_skipped++; seg_global++; continue; }
                    seg_global++;
                    if (write_pos >= total_frames) { fprintf(stderr, "VAE tiled: frame overflow at %d/%d\n", write_pos, total_frames); return 1; }
                    float *dstf = out_frames + (size_t)write_pos*3*PH*PW;
                    for (int c = 0; c < 3; c++) {
                        const float *srcf = canvas + (((size_t)c*Fclip + sf)*PH)*PW;
                        float *dstp = dstf + (size_t)c*PH*PW;
                        int blend = (f < sg->blend_frames && pending_n > 0);
                        float wa = 0.0f, wb = 1.0f;
                        const float *pendf = NULL;
                        if (blend) { float pp = (float)f/(float)sg->blend_frames; wa = 1.0f-pp; wb = pp; pendf = pending + (((size_t)c*H3V_FRAME_OVERLAP + f)*PH)*PW; }
                        for (int i2 = 0; i2 < PH*PW; i2++) {
                            float v = srcf[i2]*wb + (pendf ? pendf[i2]*wa : 0.0f);
                            v = v*PIX_STD[c] + PIX_MEAN[c];
                            dstp[i2] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
                        }
                    }
                    write_pos++;
                }
                if (sg->blend_frames > 0) pending_n = 0;
            }
            free(canvas); free(wcanvas); canvas = NULL; wcanvas = NULL;
        }
    } /* chunk */
    if (tiled) {
        if (pending_n > 0) {
            static const float PIX_MEAN[3] = {0.485f, 0.456f, 0.406f};
            static const float PIX_STD[3] = {0.229f, 0.224f, 0.225f};
            for (int f = 0; f < pending_n; f++) {
                if (write_pos >= total_frames) { fprintf(stderr, "VAE tiled: pending overflow\n"); return 1; }
                float *dstf = out_frames + (size_t)write_pos*3*PH*PW;
                for (int c = 0; c < 3; c++) {
                    const float *srcf = pending + (((size_t)c*H3V_FRAME_OVERLAP + f)*PH)*PW;
                    float *dstp = dstf + (size_t)c*PH*PW;
                    for (int i2 = 0; i2 < PH*PW; i2++) {
                        float v = srcf[i2]*PIX_STD[c] + PIX_MEAN[c];
                        dstp[i2] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
                    }
                }
                write_pos++;
            }
            pending_n = 0;
        }
        if (write_pos != total_frames) { fprintf(stderr, "VAE tiled: wrote %d frames, plan says %d\n", write_pos, total_frames); return 1; }
        {
            int want_skip = h3v_temporal_pad_frames(lt, pad_tokens);
            if (pad_skipped != want_skip) { fprintf(stderr, "VAE tiled: discarded %d pad frames, plan says %d\n", pad_skipped, want_skip); return 1; }
            if (pad_skipped > 0) fprintf(stderr, "VAE tiled: discarded %d pad-duplicate tail frames (reference semantics)\n", pad_skipped);
        }
        FILE *out = fopen(argv[3], "wb");
        if (!out) { fprintf(stderr, "cannot write %s\n", argv[3]); return 1; }
        fwrite(out_frames, sizeof(float), (size_t)total_frames*3*PH*PW, out); fclose(out);
        fprintf(stderr, "  Done (tiled %dx%d, %d chunks) -> %s (%d frames)\n", nxtiles, nytiles, num_chunks, argv[3], total_frames);
    } else {
        FILE *out=fopen(argv[3],"wb"); int od[2]={num_patches,VAE_OUT};
        fwrite(od,8,1,out); fwrite(output,sizeof(float),num_patches*VAE_OUT,out); fclose(out);
        fprintf(stderr,"  Done -> %s\n",argv[3]);
    }
    free(output); free(cpu); free(rope_cos); free(rope_sin); free(rope2_cos); free(rope2_sin);
    free(embed_full); free(tilebuf); free(out_frames); free(pending); free(ytiles); free(xtiles);
    return 0;
}
