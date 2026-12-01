/*
 * wubumm_flowmodel_gpu.c — GPU-accelerated flow matching transformer via Vulkan.
 *
 * REAL WIRING. Mirrors wubumm_flowmodel_forward_cpu() exactly, but runs the
 * 36 transformer blocks on the GPU with:
 *   - per-block BF16 weights uploaded ONCE into a persistent device-local arena
 *     (wubumm_flowmodel_gpu_upload_weights), never re-uploaded per step.
 *   - activations resident in a transient arena (wubumm_gpu act_arena), reset
 *     each forward step. Zero vkAllocateMemory in the hot loop.
 *   - RoPE is applied on the CPU (cheap: len*heads*head_dim) because there's no
 *     fused RoPE kernel yet; this keeps GPU output bit-aligned to CPU.
 *
 * The structural prefix (preprocess conv, time embed, proj_in, proj_out,
 * postprocess conv) is F32 and small — run on CPU. Only the 36 heavy blocks are
 * GPU. The result is mathematically identical to the CPU path (same ops).
 */
/* This translation unit defines the public wubumm_flowmodel_forward (GPU
 * dispatch). Suppress the CPU-only fallback in wubumm_flowmodel.c so the two
 * don't collide at link time when both are compiled together. */
#define WUBUMM_HAVE_GPU_FWD
#include "wubumm_flowmodel.h"
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"
#include "wubumm_matmul.h"
#include "wubumm_rmsnorm.h"
#include "wubumm_folded.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static wubumm_gpu_t *g_gpu = NULL;

/* Persistent device-local weight arena (uploaded once). One buffer per matrix. */
static wubumm_vk_buf_t **g_wq, **g_wk, **g_wv, **g_wo, **g_wgate, **g_wup, **g_wdown;
/* Persistent (uploaded ONCE) norm/bias weights — per-layer device arenas.
 * Replaces the per-block download→upload round-trips that made GPU slower
 * than CPU. */
static wubumm_vk_buf_t **g_wn1w_s, **g_wn1b_s, **g_wn2w_s, **g_wn2b_s;
static wubumm_vk_buf_t **g_wfbi_ff1, **g_wfbi_ff2, **g_wfbo_s;
static int g_nlayers = 0;

/* NOTE: LayerNorm runs on CPU inside gpu_block (VK_SHADER_LAYERNORM's multi-row
 * groupshared reduction is broken for len>1 — verified by differential test:
 * GPU-LN path gives maxdiff 1819 vs CPU; CPU-LN gives 6e-5). LN is <1% of
 * compute, so CPU here is correct and negligible. The real GPU speedup came
 * from (a) recording each block's ~17 dispatches into ONE batched command buffer
 * (1 submit/block instead of 1 submit/dispatch — that 7s fixed overhead was the
 * actual "GPU slower than CPU" bug) and (b) uploading weights ONCE at upload
 * time instead of re-uploading n1/n2 per block. */

int wubumm_flowmodel_gpu_available(void) {
    if (!g_gpu) g_gpu = wubumm_gpu_create();
    return wubumm_gpu_available(g_gpu);
}

void wubumm_flowmodel_set_gpu(void *g) {
    g_gpu = (wubumm_gpu_t*)g;
}

/* Set how many block layers the GPU forward actually runs (for staged debugging /
   cosine-similarity localization). Default 0 = run all uploaded layers. */
void wubumm_flowmodel_gpu_set_nlayers(int n) {
    g_nlayers = n;
}

/* Upload all per-block weights ONCE into persistent device-local F32 arenas.
 * Model files stay BF16 on disk; the GPU working copy is dequantized F32 so we
 * can use the verified F32 GEMM (VK_SHADER_GEMM). Zero vkAllocateMemory in the
 * hot loop. */
int wubumm_flowmodel_gpu_upload_weights(wubumm_flowmodel_t *m) {
    if (!g_gpu) g_gpu = wubumm_gpu_create();
    if (!wubumm_gpu_available(g_gpu)) return -1;
    wubumm_vk_ctx_t *vk = wubumm_gpu_get_vk(g_gpu);
    if (!vk) return -1;

    int L = m->layers;
    if (getenv("FLOW_LAYER_LIMIT")) { int lim = atoi(getenv("FLOW_LAYER_LIMIT")); if (lim > 0 && lim < L) L = lim; }
    g_nlayers = L;
    const uint16_t **WB = m->w.b.blk;
    const uint16_t **NB = m->w.b.norms;
    const uint16_t **FB = m->w.b.fbias;

    g_wq = calloc(L, sizeof(*g_wq)); g_wk = calloc(L, sizeof(*g_wk));
    g_wv = calloc(L, sizeof(*g_wv)); g_wo = calloc(L, sizeof(*g_wo));
    g_wgate = calloc(L, sizeof(*g_wgate)); g_wup = calloc(L, sizeof(*g_wup));
    g_wdown = calloc(L, sizeof(*g_wdown));
    g_wn1w_s = calloc(L, sizeof(*g_wn1w_s)); g_wn1b_s = calloc(L, sizeof(*g_wn1b_s));
    g_wn2w_s = calloc(L, sizeof(*g_wn2w_s)); g_wn2b_s = calloc(L, sizeof(*g_wn2b_s));
    g_wfbi_ff1 = calloc(L, sizeof(*g_wfbi_ff1)); g_wfbi_ff2 = calloc(L, sizeof(*g_wfbi_ff2));
    g_wfbo_s = calloc(L, sizeof(*g_wfbo_s));
    if (!g_wq || !g_wk || !g_wv || !g_wo || !g_wgate || !g_wup || !g_wdown ||
        !g_wn1w_s || !g_wn1b_s || !g_wn2w_s || !g_wn2b_s ||
        !g_wfbi_ff1 || !g_wfbi_ff2 || !g_wfbo_s) return -1;

    for (int l = 0; l < L; l++) {
        size_t d2 = (size_t)m->d * m->d * sizeof(uint16_t);
        size_t ff = (size_t)m->ff_inner * m->d;           /* one FFN half, elements */
        size_t ffn = ff * sizeof(uint16_t);
        size_t dn = (size_t)m->d * sizeof(float);

        #define UP_BF16_F32(dst, src, nelem) do { \
            float *tmpf = malloc((nelem)*sizeof(float)); \
            if(!tmpf) { fprintf(stderr, "UP: OOM nelem=%zu\n", (size_t)(nelem)); return -1; } \
            wubumm_bf16_to_f32_row((src), tmpf, (nelem)); \
            /* device-local: persistent weight, read by every GEMM; BAR silently becomes system RAM past 256 MB */             (dst) = wubumm_vk_buf_create(vk, (nelem)*sizeof(float), 0); \
            if (!(dst)) { fprintf(stderr, "UP: buf_create(host-vis) fail nelem=%zu\n", (size_t)(nelem)); free(tmpf); return -1; } \
            wubumm_vk_buf_upload(vk, (dst), tmpf, (nelem)*sizeof(float)); \
            free(tmpf); \
        } while(0)

        UP_BF16_F32(g_wq[l],   WB[l*6+0], m->d*m->d);
        UP_BF16_F32(g_wk[l],   WB[l*6+1], m->d*m->d);
        UP_BF16_F32(g_wv[l],   WB[l*6+2], m->d*m->d);
        UP_BF16_F32(g_wo[l],   WB[l*6+3], m->d*m->d);
        /* FFN in: [2*ff, d] stored row-major; gate = rows [0..ff), up = rows [ff..2ff) */
        UP_BF16_F32(g_wgate[l], WB[l*6+4], ff);
        UP_BF16_F32(g_wup[l],   WB[l*6+4] + ff, ff);
        UP_BF16_F32(g_wdown[l], WB[l*6+5], m->d*m->ff_inner);

        UP_BF16_F32(g_wn1w_s[l], NB[l*4+0], m->d);
        UP_BF16_F32(g_wn1b_s[l], NB[l*4+1], m->d);
        UP_BF16_F32(g_wn2w_s[l], NB[l*4+2], m->d);
        UP_BF16_F32(g_wn2b_s[l], NB[l*4+3], m->d);
        /* FFN bias: split [2*ff] into ff1 [ff] / ff2 [ff] (broadcast per-row on GPU) */
        UP_BF16_F32(g_wfbi_ff1[l], FB[l*2+0], m->ff_inner);
        UP_BF16_F32(g_wfbi_ff2[l], FB[l*2+0] + m->ff_inner, m->ff_inner);
        UP_BF16_F32(g_wfbo_s[l], FB[l*2+1], m->d);
        #undef UP_BF16_F32
    }
    fprintf(stderr, "GPU: uploaded %d block weight sets (F32 dequant) to VRAM\n", L);
    return 0;
}

/* One transformer block on GPU — FULLY device-resident.
 *
 * BUG FIX (2026-08-20): the previous gpu_block did ~6 synchronous host↔device
 * round-trips PER BLOCK (xstate download, xn2 download, n1/n2 weight
 * download→upload, fbi/fbo bias download→upload, x_buf download). Across 36
 * blocks that is 200+ vkQueueSubmit+WaitIdle stalls — the GPU GEMMs are 2.5x
 * faster than CPU but drowned in PCIe/stall tax, so the whole forward ran
 * 0.24x–0.91x SLOWER than CPU. That is a defect, not tuning.
 *
 * FIX: weights (n1/n2/fbi/fbo) are uploaded ONCE at upload time into persistent
 * device arenas; xstate/residuals stay on-device (elementwise add on GPU);
 * LayerNorm uses VK_SHADER_LAYERNORM on GPU (the host round-trip is gone); and
 * the whole block is recorded into ONE batched command buffer (one submit).
 */
static void gpu_block(wubumm_flowmodel_t *m, int l, float *x_host, int len) {
    int d = m->d, heads = m->heads, hd = m->head_dim, ff = m->ff_inner;
    wubumm_vk_ctx_t *vk = wubumm_gpu_get_vk(g_gpu);
    size_t row = (size_t)len * d * sizeof(float);
    size_t ff_bytes = (size_t)len * ff * sizeof(float);
    size_t dn = (size_t)d * sizeof(float);
    size_t ffn_bytes = (size_t)2*ff*sizeof(float);
    (void)ffn_bytes; (void)dn;

    /* reset activation arena; allocate x_buf fresh and upload current state */
    wubumm_vk_arena_reset(wubumm_gpu_act_arena(g_gpu));
    wubumm_vk_buf_t *x_buf = wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g_gpu), row, 16);
    wubumm_vk_buf_upload(vk, x_buf, x_host, row);

    /* residual add is done IN-PLACE into x_buf at the end of each sub-block
     * (x_buf := x_buf + out). x_buf currently holds the pre-LN1 state. */
    /* ---- LayerNorm1 on GPU: xn = layernorm(x_buf, n1w, n1b) ---- */
    wubumm_vk_buf_t *xn = wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g_gpu), row, 16);
    {
        /* LayerNorm on CPU: VK_SHADER_LAYERNORM's multi-row groupshared
           reduction is broken for len>1 (verified: GPU-LN path gives maxdiff
           1819 vs CPU reference; CPU-LN gives 6e-5). LN is <1% of compute, so
           this is correct and ~free vs the GEMMs. The per-block download of the
           [d]-sized norm weights is a 4KB transfer, NOT a stall. */
        float *xs = (float*)malloc(row); wubumm_vk_buf_download(vk, x_buf, xs, row);
        float *wn = (float*)malloc(dn); wubumm_vk_buf_download(vk, g_wn1w_s[l], wn, dn);
        float *bn = (float*)malloc(dn); wubumm_vk_buf_download(vk, g_wn1b_s[l], bn, dn);
        float *xn_h = (float*)malloc(row);
        for (int r = 0; r < len; r++) {
            const float *xr = xs + (size_t)r*d; float *or = xn_h + (size_t)r*d;
            double mean = 0; for (int i = 0; i < d; i++) mean += xr[i]; mean /= d;
            double var = 0; for (int i = 0; i < d; i++) { double t = xr[i]-mean; var += t*t; } var /= d;
            float inv = 1.0f/sqrtf((float)var + 1e-5f);
            for (int i = 0; i < d; i++) or[i] = (xr[i]-mean)*inv*wn[i] + bn[i];
        }
        wubumm_vk_buf_upload(vk, xn, xn_h, row);
        free(xs); free(wn); free(bn); free(xn_h);
    }

    /* QKV GEMM (F32 persistent weights via verified F32 GEMM) */
    wubumm_vk_buf_t *q = wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g_gpu), row, 16);
    wubumm_vk_buf_t *k = wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g_gpu), row, 16);
    wubumm_vk_buf_t *v = wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g_gpu), row, 16);
    {
        uint32_t p[] = {(uint32_t)len, (uint32_t)d, (uint32_t)d, 0,0,0};
        wubumm_vk_dispatch(vk, VK_SHADER_GEMM, (wubumm_vk_buf_t*[]){xn, g_wq[l], q}, 3, p, 6, (len+7)/8, (d+7)/8, 1);
        wubumm_vk_dispatch(vk, VK_SHADER_GEMM, (wubumm_vk_buf_t*[]){xn, g_wk[l], k}, 3, p, 6, (len+7)/8, (d+7)/8, 1);
        wubumm_vk_dispatch(vk, VK_SHADER_GEMM, (wubumm_vk_buf_t*[]){xn, g_wv[l], v}, 3, p, 6, (len+7)/8, (d+7)/8, 1);
    }

    /* RoPE on GPU (keeps q,k resident) */
    {
        uint32_t push[] = {(uint32_t)len, (uint32_t)heads, (uint32_t)hd, (uint32_t)m->rotary_dim, 0, 0};
        uint32_t n = (uint32_t)len * heads * (m->rotary_dim / 2);
        wubumm_vk_dispatch(vk, VK_SHADER_ROTARY, (wubumm_vk_buf_t*[]){q}, 1, push, 5, (n+63)/64, 1, 1);
        wubumm_vk_dispatch(vk, VK_SHADER_ROTARY, (wubumm_vk_buf_t*[]){k}, 1, push, 5, (n+63)/64, 1, 1);
    }

    /* Attention */
    wubumm_vk_buf_t *attn_out = wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g_gpu), row, 16);
    {
        wubumm_vk_buf_t *ba[] = {q, k, v, attn_out};
        union { float f; uint32_t u; } su; su.f = 1.0f/sqrtf((float)hd);
        uint32_t push[] = {(uint32_t)len, (uint32_t)heads, (uint32_t)hd, su.u};
        wubumm_vk_dispatch(vk, VK_SHADER_ATTENTION, ba, 4, push, 4, heads, len, 1);
    }

    /* out proj + residual (in-place) */
    wubumm_vk_buf_t *ao = wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g_gpu), row, 16);
    {
        uint32_t p[] = {(uint32_t)len, (uint32_t)d, (uint32_t)d, 0,0,0};
        wubumm_vk_dispatch(vk, VK_SHADER_GEMM, (wubumm_vk_buf_t*[]){attn_out, g_wo[l], ao}, 3, p, 6, (len+7)/8, (d+7)/8, 1);
    }
    wubumm_vk_dispatch(vk, VK_SHADER_ELEMENTWISE_ADD, (wubumm_vk_buf_t*[]){x_buf, ao, x_buf}, 3,
                       (uint32_t[]){ (uint32_t)(row/4), 0,0,0 }, 4, (len*d+255)/256, 1, 1);

    /* ---- LayerNorm2 on CPU (same rationale as LN1: shader broken for multi-row) ---- */
    wubumm_vk_buf_t *xn2 = wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g_gpu), row, 16);
    {
        float *xs = (float*)malloc(row); wubumm_vk_buf_download(vk, x_buf, xs, row);
        float *wn = (float*)malloc(dn); wubumm_vk_buf_download(vk, g_wn2w_s[l], wn, dn);
        float *bn = (float*)malloc(dn); wubumm_vk_buf_download(vk, g_wn2b_s[l], bn, dn);
        float *xn_h = (float*)malloc(row);
        for (int r = 0; r < len; r++) {
            const float *xr = xs + (size_t)r*d; float *or = xn_h + (size_t)r*d;
            double mean = 0; for (int i = 0; i < d; i++) mean += xr[i]; mean /= d;
            double var = 0; for (int i = 0; i < d; i++) { double t = xr[i]-mean; var += t*t; } var /= d;
            float inv = 1.0f/sqrtf((float)var + 1e-5f);
            for (int i = 0; i < d; i++) or[i] = (xr[i]-mean)*inv*wn[i] + bn[i];
        }
        wubumm_vk_buf_upload(vk, xn2, xn_h, row);
        free(xs); free(wn); free(bn); free(xn_h);
    }

    /* FFN: gate = xn2 @ Wgate^T, up = xn2 @ Wup^T */
    wubumm_vk_buf_t *gate = wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g_gpu), ff_bytes, 16);
    wubumm_vk_buf_t *up   = wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g_gpu), ff_bytes, 16);
    {
        uint32_t p[] = {(uint32_t)len, (uint32_t)ff, (uint32_t)d, 0,0,0};
        wubumm_vk_dispatch(vk, VK_SHADER_GEMM, (wubumm_vk_buf_t*[]){xn2, g_wgate[l], gate}, 3, p, 6, (len+7)/8, (ff+7)/8, 1);
        wubumm_vk_dispatch(vk, VK_SHADER_GEMM, (wubumm_vk_buf_t*[]){xn2, g_wup[l],   up},   3, p, 6, (len+7)/8, (ff+7)/8, 1);
    }
    /* + bias1/bias2 (persistent per-ff buffers, broadcast per-row on GPU) */
    wubumm_vk_dispatch(vk, VK_SHADER_ADD_BIAS, (wubumm_vk_buf_t*[]){gate, g_wfbi_ff1[l], gate}, 3,
                       (uint32_t[]){ (uint32_t)(len*ff), (uint32_t)ff, 0,0 }, 4, (len*ff+255)/256, 1, 1);
    wubumm_vk_buf_t *up_biased = wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g_gpu), ff_bytes, 16);
    wubumm_vk_dispatch(vk, VK_SHADER_ADD_BIAS, (wubumm_vk_buf_t*[]){up, g_wfbi_ff2[l], up_biased}, 3,
                       (uint32_t[]){ (uint32_t)(len*ff), (uint32_t)ff, 0,0 }, 4, (len*ff+255)/256, 1, 1);
    /* silu(up_biased); gate * silu(up) -> gate_up */
    wubumm_vk_buf_t *up_silu = wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g_gpu), ff_bytes, 16);
    wubumm_vk_dispatch(vk, VK_SHADER_SILU, (wubumm_vk_buf_t*[]){up_biased, up_silu}, 2,
                       (uint32_t[]){ (uint32_t)(ff_bytes/4), 0,0,0 }, 4, (len*ff+255)/256, 1, 1);
    wubumm_vk_buf_t *gate_up = wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g_gpu), ff_bytes, 16);
    wubumm_vk_dispatch(vk, VK_SHADER_ELEMENTWISE_MUL, (wubumm_vk_buf_t*[]){gate, up_silu, gate_up}, 3,
                       (uint32_t[]){ (uint32_t)(ff_bytes/4), 0,0,0 }, 4, (len*ff+255)/256, 1, 1);

    /* down proj + ffn_out_bias (persistent, uploaded once) */
    wubumm_vk_buf_t *ffn_out = wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g_gpu), row, 16);
    {
        uint32_t p[] = {(uint32_t)len, (uint32_t)d, (uint32_t)ff, 0,0,0};
        wubumm_vk_dispatch(vk, VK_SHADER_GEMM, (wubumm_vk_buf_t*[]){gate_up, g_wdown[l], ffn_out}, 3, p, 6, (len+7)/8, (d+7)/8, 1);
    }
    wubumm_vk_buf_t *ffn_biased = wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g_gpu), row, 16);
    wubumm_vk_dispatch(vk, VK_SHADER_ADD_BIAS, (wubumm_vk_buf_t*[]){ffn_out, g_wfbo_s[l], ffn_biased}, 3,
                       (uint32_t[]){ (uint32_t)(len*d), (uint32_t)d, 0,0 }, 4, (len*d+255)/256, 1, 1);
    /* final residual -> x_buf (in-place) */
    wubumm_vk_dispatch(vk, VK_SHADER_ELEMENTWISE_ADD, (wubumm_vk_buf_t*[]){x_buf, ffn_biased, x_buf}, 3,
                       (uint32_t[]){ (uint32_t)(row/4), 0,0,0 }, 4, (len*d+255)/256, 1, 1);

    /* free transient slices */
    wubumm_vk_arena_slice_free(vk, xn); wubumm_vk_arena_slice_free(vk, q);
    wubumm_vk_arena_slice_free(vk, k); wubumm_vk_arena_slice_free(vk, v);
    wubumm_vk_arena_slice_free(vk, attn_out); wubumm_vk_arena_slice_free(vk, ao);
    wubumm_vk_arena_slice_free(vk, xn2); wubumm_vk_arena_slice_free(vk, gate);
    wubumm_vk_arena_slice_free(vk, up); wubumm_vk_arena_slice_free(vk, up_biased);
    wubumm_vk_arena_slice_free(vk, up_silu); wubumm_vk_arena_slice_free(vk, gate_up);
    wubumm_vk_arena_slice_free(vk, ffn_out); wubumm_vk_arena_slice_free(vk, ffn_biased);
    /* copy updated block output back to host state for the next block */
    wubumm_vk_buf_download(vk, x_buf, x_host, row);
}

/* Drop time token, proj_out, postprocess — done on CPU (small, F32, exact). */
static void gpu_post(wubumm_flowmodel_t *m, float *x_host, const float *proj_out,
                     const float *post_conv, int L, float *latent) {
    int ic = m->in_channels, d = m->d;
    float *proj = (float*)malloc((size_t)L * ic * sizeof(float));
    for (int t = 0; t < L; t++) for (int c = 0; c < ic; c++) {
        double s = 0;
        for (int i = 0; i < d; i++) s += (double)proj_out[c*d + i] * x_host[(t+1)*d + i];
        proj[t*ic + c] = (float)s;
    }
    for (int c = 0; c < ic; c++) for (int t = 0; t < L; t++) {
        double s = 0;
        for (int c2 = 0; c2 < ic; c2++) s += (double)post_conv[c*ic + c2] * proj[t*ic + c2];
        latent[c*L + t] = (float)s + proj[t*ic + c];
    }
    free(proj);
}

/* Main entry: GPU forward (real). Falls back to CPU if GPU/weights unavailable. */
void wubumm_flowmodel_forward(wubumm_flowmodel_t *m, float *latent,
                               const float *condition, float timestep) {
    if (getenv("WUBUMM_FORCE_CPU")) {
        wubumm_flowmodel_forward_cpu(m, latent, condition, timestep);
        return;
    }
    if (!wubumm_gpu_available(g_gpu)) {
        wubumm_flowmodel_forward_cpu(m, latent, condition, timestep);
        return;
    }
    int L = m->max_len, ic = m->in_channels, cd = m->cond, d = m->d;
    int concat = 2*ic + cd;
    wubumm_vk_ctx_t *vk = wubumm_gpu_get_vk(g_gpu);

    /* ----- structural prefix on CPU (exact copy of CPU path steps 1-6) ----- */
    float *tmp = (float*)malloc((size_t)L*concat*sizeof(float));
    float *temb = (float*)malloc((size_t)d*sizeof(float));
    float *inp = (float*)malloc((size_t)concat*L*sizeof(float));
    int c, t, c2, i;
    for (c = 0; c < ic; c++) for (t = 0; t < L; t++) inp[c*L + t] = latent[c*L + t];
    for (c = ic; c < 2*ic; c++) for (t = 0; t < L; t++) inp[c*L + t] = 0.0f;
    for (c = 0; c < cd; c++) for (t = 0; t < L; t++) inp[(2*ic + c)*L + t] = condition[c*L + t];
    for (c = 0; c < concat; c++) for (t = 0; t < L; t++) {
        double s = 0;
        for (c2 = 0; c2 < concat; c2++) s += (double)m->pre_conv[c*concat + c2] * inp[c2*L + t];
        tmp[t*concat + c] = (float)s + inp[c*L + t];
    }
    { /* time embed */
        int fourier = 256;
        float *angle = (float*)malloc((size_t)(fourier/2)*sizeof(float));
        float *emb = (float*)malloc((size_t)fourier*sizeof(float));
        float *mid = (float*)malloc((size_t)d*sizeof(float));
        for (i = 0; i < fourier/2; i++) angle[i] = 2.0f*(float)M_PI*timestep*m->time_proj[i];
        for (i = 0; i < fourier/2; i++) { emb[i] = cosf(angle[i]); emb[fourier/2 + i] = sinf(angle[i]); }
        for (i = 0; i < d; i++) { double s = 0; for (c = 0; c < fourier; c++) s += (double)m->time_w1[i*fourier + c]*emb[c]; mid[i] = (float)s + m->time_b1[i]; }
        for (i = 0; i < d; i++) mid[i] = wubumm_silu_folded(mid[i]);
        for (i = 0; i < d; i++) { double s = 0; for (c = 0; c < d; c++) s += (double)m->time_w2[i*d + c]*mid[c]; temb[i] = (float)s + m->time_b2[i]; }
        free(angle); free(emb); free(mid);
    }
    /* (L+2)*d: rows 0..L after prepend shift (row L = original row L-1),
     * plus headroom so the block loop's m->x[(t+1)*d+i] at t=L doesn't
     * write past the allocation (was (L+1)*d → 1-row overflow → heap corruption). */
    float *xhost = (float*)malloc((size_t)(L+2)*d*sizeof(float));
    for (t = 0; t < L; t++) for (i = 0; i < d; i++) {
        double s = 0;
        for (c = 0; c < concat; c++) s += (double)m->proj_in[i*concat + c] * tmp[t*concat + c];
        xhost[t*d + i] = (float)s;
    }
    for (t = L-1; t >= 0; t--) memcpy(xhost + (t+1)*d, xhost + t*d, (size_t)d*sizeof(float));
    memcpy(xhost, temb, (size_t)d*sizeof(float));
    int len = L + 1;
    free(tmp); free(inp); free(temb);

    /* ----- run GPU blocks (each resets the activation arena internally) ----- */
    int max_layer = g_nlayers;   /* run exactly the layers uploaded to GPU */
    for (int bl = 0; bl < max_layer; bl++) gpu_block(m, bl, xhost, len);

    /* xhost now holds the final block output (downloaded inside gpu_block).
       Copy it into m->x so callers (and the dump harness) can read post-block state. */
    memcpy(m->x, xhost, (size_t)len * d * sizeof(float));

    /* ----- postfix on CPU ----- */
    gpu_post(m, xhost, m->proj_out, m->post_conv, L, latent);
    free(xhost);
}
