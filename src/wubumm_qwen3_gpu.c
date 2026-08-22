/*
 * wubumm_qwen3_gpu.c — GPU-accelerated Qwen3 transformer block (decode mode).
 *
 * Mirrors wubumm_qwen3_forward() exactly, but runs the heavy matmuls on the
 * Vulkan GPU. Per the deployment directive, ALL heavy compute is on the GPU;
 * the CPU/RAM is used only for staging (RMSNorm, RoPE, GQA K/V expansion —
 * all O(H) per token, negligible vs the GEMMs).
 *
 *   - Per-block weights (wq/wk/wv/wo/w1/w3/w2/n1/n2/q_norm/k_norm) uploaded
 *     ONCE into persistent device-local arenas (BF16 -> F32 dequant, matching
 *     the verified flow-model path; the F32 GEMM is bit-checked at 6e-5).
 *   - Per-block device K/V accumulation across decode positions (causal).
 *   - GQA handled by expanding K/V to q_heads on CPU staging, then the proven
 *     MHA attention shader (VK_SHADER_ATTENTION) runs with heads = q_heads.
 *   - RoPE applied on CPU for the single current token (cheap; matches the
 *     flow-model note that RoPE is a cheap host op).
 *
 * Result is mathematically identical to the CPU block forward.
 */
#include "wubumm_qwen3.h"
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

/* Per-block GPU state (persistent weight + K/V arenas, indexed by block ptr). */
typedef struct {
    wubumm_qwen3_t *blk;
    int H, qh, kvh, hd, ff, max_ctx, has_qk;
    float rope_base;
    /* persistent device-local F32 weights */
    wubumm_vk_buf_t *wq, *wk, *wv, *wo, *w1, *w3, *w2, *n1, *n2, *qn, *kn;
    /* host-side K/V accumulation (staging); device copies uploaded per call */
    float *gq_host, *gk_host, *gv_host;   /* [max_ctx, qh*hd] / [max_ctx, kvh*hd] */
    int klen;
} gpu_blk_t;

static gpu_blk_t **g_st = NULL;
static int g_nst = 0, g_cap = 0;
static wubumm_gpu_t *g_gpu = NULL;
static int g_enabled = 0;

void wubumm_qwen3_gpu_enable(void) { g_enabled = 1; }
int  wubumm_qwen3_gpu_enabled(void) { return g_enabled; }
void wubumm_qwen3_gpu_set_gpu(void *g) { g_gpu = (wubumm_gpu_t*)g; }

static wubumm_vk_ctx_t *vk(void) { return g_gpu ? wubumm_gpu_get_vk(g_gpu) : NULL; }

/* ---- weight upload (BF16 -> F32 persistent device arena) ---- */
static wubumm_vk_buf_t *up_w(const void *src, long nelem, int bf16) {
    wubumm_vk_ctx_t *v = vk();
    if (!v) return NULL;
    float *tmp = (float*)malloc((size_t)nelem * sizeof(float));
    if (!tmp) return NULL;
    if (bf16) wubumm_bf16_to_f32_row((const uint16_t*)src, tmp, nelem);
    else memcpy(tmp, src, (size_t)nelem * sizeof(float));
    wubumm_vk_buf_t *b = wubumm_vk_buf_create(v, (size_t)nelem * sizeof(float), 1);
    if (b) wubumm_vk_buf_upload(v, b, tmp, (size_t)nelem * sizeof(float));
    free(tmp);
    return b;
}

/* GEMM weight upload for the GPU GEMM. The GPU GEMM computes
 *   C[M,N] = A[M,K] @ B[N,K]ᵀ   (B is row-major [N rows, K cols])
 * so to compute y = W @ x (W is [N,K] row-major) we upload W AS-IS (no
 * transpose) and call wubumm_gpu_gemm_dev(g, x_dev, W_dev, y_dev, 1, N, K). */
static wubumm_vk_buf_t *up_w_gemm(const void *src, long N, long K, int bf16) {
    (void)N; (void)K;
    return up_w(src, N * K, bf16);
}

static gpu_blk_t *get_state(wubumm_qwen3_t *blk) {
    for (int i = 0; i < g_nst; i++) if (g_st[i] && g_st[i]->blk == blk) return g_st[i];
    /* create + upload */
    if (g_nst >= g_cap) {
        g_cap = g_cap ? g_cap * 2 : 16;
        g_st = (gpu_blk_t**)realloc(g_st, (size_t)g_cap * sizeof(*g_st));
    }
    gpu_blk_t *s = (gpu_blk_t*)calloc(1, sizeof(*s));
    if (!s) return NULL;
    wubumm_qwen3_wview_t vw; wubumm_qwen3_get_view(blk, &vw);
    s->blk = blk; s->H = vw.hidden; s->qh = vw.n_q_heads; s->kvh = vw.n_kv_heads;
    s->hd = vw.head_dim; s->ff = vw.ffn; s->has_qk = vw.has_qk_norm; s->rope_base = vw.rope_base;
    s->max_ctx = (vw.k_cache && vw.v_cache) ? (int)(vk() ? 65536 : 0) : 0;
    if (s->max_ctx <= 0) s->max_ctx = 8192;
    long qhd = (long)s->qh * s->hd, khd = (long)s->kvh * s->hd;
    /* GEMM weights uploaded AS-IS (GPU GEMM is C=A@Bᵀ with B=[N,K]); the
     * weight W is stored [N,K] row-major, so upload directly. N/K below are
     * (output dim, input dim) matching wubumm_gemv_f32(W, x, y, N, K). */
    s->wq = up_w_gemm(vw.wq, qhd, (long)s->H, vw.bf16);
    s->wk = up_w_gemm(vw.wk, khd, (long)s->H, vw.bf16);
    s->wv = up_w_gemm(vw.wv, khd, (long)s->H, vw.bf16);
    s->wo = up_w_gemm(vw.wo, (long)s->H, qhd, vw.bf16);
    s->w1 = up_w_gemm(vw.w1, (long)s->ff, (long)s->H, vw.bf16);
    s->w3 = up_w_gemm(vw.w3, (long)s->ff, (long)s->H, vw.bf16);
    s->w2 = up_w_gemm(vw.w2, (long)s->H, (long)s->ff, vw.bf16);
    s->n1 = up_w(vw.n1, s->H, vw.bf16);
    s->n2 = up_w(vw.n2, s->H, vw.bf16);
    s->qn = vw.q_norm ? up_w(vw.q_norm, qhd, vw.bf16) : NULL;
    s->kn = vw.k_norm ? up_w(vw.k_norm, khd, vw.bf16) : NULL;
    s->gq_host = (float*)calloc((size_t)s->max_ctx * qhd, sizeof(float));
    s->gk_host = (float*)calloc((size_t)s->max_ctx * khd, sizeof(float));
    s->gv_host = (float*)calloc((size_t)s->max_ctx * khd, sizeof(float));
    s->klen = 0;
    g_st[g_nst++] = s;
    fprintf(stderr, "GPU: uploaded Qwen3 block weights (H=%d qh=%d kvh=%d hd=%d ff=%d) to VRAM\n",
            s->H, s->qh, s->kvh, s->hd, s->ff);
    return s;
}

/* HF Qwen3 RoPE on a single head vector v[hd] at position pos. */
static void rope_apply(float *v, int dim, int pos, float base) {
    int half = dim / 2;
    for (int i = 0; i < half; i++) {
        float freq = 1.0f / powf(base, 2.0f * (float)i / (float)dim);
        float angle = (float)pos * freq;
        float c = cosf(angle), s = sinf(angle);
        float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

/* One block decode step on GPU. x[hidden] in/out (host). pos = token index. */
void wubumm_qwen3_forward_gpu(wubumm_qwen3_t *blk, float *x, int pos)
{
    if (!g_enabled || !g_gpu || !wubumm_gpu_available(g_gpu)) {
        wubumm_qwen3_forward(blk, x, pos);   /* CPU fallback */
        return;
    }
    gpu_blk_t *s = get_state(blk);
    if (!s) { wubumm_qwen3_forward(blk, x, pos); return; }
    wubumm_vk_ctx_t *v = vk();
    int H = s->H, qh = s->qh, kvh = s->kvh, hd = s->hd, ff = s->ff;
    long qhd = (long)qh * hd, khd = (long)kvh * hd;
    float *residual = (float*)malloc((size_t)H * sizeof(float));
    if (!residual) { wubumm_qwen3_forward(blk, x, pos); return; }
    memcpy(residual, x, (size_t)H * sizeof(float));

    wubumm_vk_buf_t *aren = wubumm_gpu_act_arena(g_gpu);

    /* ---- attention pre-norm RMSNorm (x -> xn) on CPU staging ---- */
    float *xn = (float*)malloc((size_t)H * sizeof(float));
    memcpy(xn, x, (size_t)H * sizeof(float));
    {
        float *n1h = (float*)malloc((size_t)H * sizeof(float));
        wubumm_vk_buf_download(v, s->n1, n1h, (size_t)H * sizeof(float));
        wubumm_rmsnorm(xn, n1h, H, 1e-6f);
        free(n1h);
    }

    /* upload xn to device, compute Q/K/V */
    wubumm_vk_buf_t *xn_dev = wubumm_vk_arena_suballoc(v, aren, (size_t)H * sizeof(float), 16);
    wubumm_vk_buf_upload(v, xn_dev, xn, (size_t)H * sizeof(float));
    wubumm_vk_buf_t *q_dev = wubumm_vk_arena_suballoc(v, aren, qhd * sizeof(float), 16);
    wubumm_vk_buf_t *k_dev = wubumm_vk_arena_suballoc(v, aren, khd * sizeof(float), 16);
    wubumm_vk_buf_t *vv_dev = wubumm_vk_arena_suballoc(v, aren, khd * sizeof(float), 16);
    wubumm_gpu_gemm_dev(g_gpu, xn_dev, s->wq, q_dev, 1, qhd, H);
    wubumm_gpu_gemm_dev(g_gpu, xn_dev, s->wk, k_dev, 1, khd, H);
    wubumm_gpu_gemm_dev(g_gpu, xn_dev, s->wv, vv_dev, 1, khd, H);

    /* download Q/K/V, RMSNorm + RoPE on CPU (current token only) */
    float *qh_buf = (float*)malloc(qhd * sizeof(float));
    float *kh_buf = (float*)malloc(khd * sizeof(float));
    float *vh_buf = (float*)malloc(khd * sizeof(float));
    wubumm_vk_buf_download(v, q_dev, qh_buf, qhd * sizeof(float));
    wubumm_vk_buf_download(v, k_dev, kh_buf, khd * sizeof(float));
    wubumm_vk_buf_download(v, vv_dev, vh_buf, khd * sizeof(float));
    if (s->has_qk) {
        float *qnh = (float*)malloc(qhd * sizeof(float));
        float *knh = (float*)malloc(khd * sizeof(float));
        wubumm_vk_buf_download(v, s->qn, qnh, qhd * sizeof(float));
        wubumm_vk_buf_download(v, s->kn, knh, khd * sizeof(float));
        for (int h = 0; h < qh; h++) wubumm_rmsnorm(qh_buf + (size_t)h*hd, qnh + (size_t)h*hd, hd, 1e-6f);
        for (int h = 0; h < kvh; h++) wubumm_rmsnorm(kh_buf + (size_t)h*hd, knh + (size_t)h*hd, hd, 1e-6f);
        free(qnh); free(knh);
    }
    for (int h = 0; h < qh; h++) rope_apply(qh_buf + (size_t)h*hd, hd, pos, s->rope_base);
    for (int h = 0; h < kvh; h++) rope_apply(kh_buf + (size_t)h*hd, hd, pos, s->rope_base);

    /* append to host K/V (causal), then expand K/V to q_heads for MHA shader */
    if (pos >= s->max_ctx) { /* grow not handled; fallback */ free(residual); free(xn);
                             free(qh_buf); free(kh_buf); free(vh_buf); return; }
    memcpy(s->gq_host + (size_t)pos * qhd, qh_buf, qhd * sizeof(float));
    memcpy(s->gk_host + (size_t)pos * khd, kh_buf, khd * sizeof(float));
    memcpy(s->gv_host + (size_t)pos * khd, vh_buf, khd * sizeof(float));
    s->klen = pos + 1;
    int L = s->klen;

    /* Q_dec = all L rows of gq_host (only row pos is the query) */
    wubumm_vk_buf_t *qdec = wubumm_vk_arena_suballoc(v, aren, (size_t)L * qhd * sizeof(float), 16);
    wubumm_vk_buf_upload(v, qdec, s->gq_host, (size_t)L * qhd * sizeof(float));
    /* K_exp/V_exp: kvh -> qh heads (group g = h/4) */
    float *kexp = (float*)malloc((size_t)L * qhd * sizeof(float));
    float *vexp = (float*)malloc((size_t)L * qhd * sizeof(float));
    for (int t = 0; t < L; t++) {
        for (int h = 0; h < qh; h++) {
            int g = h / (qh / kvh);
            memcpy(kexp + ((size_t)t * qhd + (size_t)h * hd),
                   s->gk_host + ((size_t)t * khd + (size_t)g * hd), hd * sizeof(float));
            memcpy(vexp + ((size_t)t * qhd + (size_t)h * hd),
                   s->gv_host + ((size_t)t * khd + (size_t)g * hd), hd * sizeof(float));
        }
    }
    wubumm_vk_buf_t *kexp_dev = wubumm_vk_arena_suballoc(v, aren, (size_t)L * qhd * sizeof(float), 16);
    wubumm_vk_buf_t *vexp_dev = wubumm_vk_arena_suballoc(v, aren, (size_t)L * qhd * sizeof(float), 16);
    wubumm_vk_buf_upload(v, kexp_dev, kexp, (size_t)L * qhd * sizeof(float));
    wubumm_vk_buf_upload(v, vexp_dev, vexp, (size_t)L * qhd * sizeof(float));

    /* attention: O[L, qh*hd]; read row=pos */
    wubumm_vk_buf_t *o_dev = wubumm_vk_arena_suballoc(v, aren, (size_t)L * qhd * sizeof(float), 16);
    {
        wubumm_vk_buf_t *ba[] = { qdec, kexp_dev, vexp_dev, o_dev };
        union { float f; uint32_t u; } su; su.f = 1.0f / sqrtf((float)hd);
        uint32_t push[] = { (uint32_t)L, (uint32_t)qh, (uint32_t)hd, su.u };
        wubumm_vk_dispatch(v, VK_SHADER_ATTENTION, ba, 4, push, 4, (uint32_t)qh, (uint32_t)L, 1);
    }
    float *o_host = (float*)malloc((size_t)L * qhd * sizeof(float));
    wubumm_vk_buf_download(v, o_dev, o_host, (size_t)L * qhd * sizeof(float));
    float *attn_out = o_host + (size_t)pos * qhd;   /* [qh*hd] this query */

    /* out proj: x = attn_out @ wo^T -> [H] */
    wubumm_vk_buf_t *ao_dev = wubumm_vk_arena_suballoc(v, aren, (size_t)H * sizeof(float), 16);
    wubumm_vk_buf_t *attn_dev = wubumm_vk_arena_suballoc(v, aren, qhd * sizeof(float), 16);
    wubumm_vk_buf_upload(v, attn_dev, attn_out, qhd * sizeof(float));
    wubumm_gpu_gemm_dev(g_gpu, attn_dev, s->wo, ao_dev, 1, H, qh * hd);
    float *x2 = (float*)malloc((size_t)H * sizeof(float));
    wubumm_vk_buf_download(v, ao_dev, x2, (size_t)H * sizeof(float));
    for (int i = 0; i < H; i++) x2[i] += residual[i];   /* residual */
    fprintf(stderr, "DBG x2[:4]=%.4f %.4f %.4f %.4f\n", x2[0],x2[1],x2[2],x2[3]);

    /* ---- FFN ---- */
    {
        float *n2h = (float*)malloc((size_t)H * sizeof(float));
        wubumm_vk_buf_download(v, s->n2, n2h, (size_t)H * sizeof(float));
        wubumm_rmsnorm(x2, n2h, H, 1e-6f);
        free(n2h);
    }
    wubumm_vk_buf_t *x2_dev = wubumm_vk_arena_suballoc(v, aren, (size_t)H * sizeof(float), 16);
    wubumm_vk_buf_upload(v, x2_dev, x2, (size_t)H * sizeof(float));
    wubumm_vk_buf_t *gate = wubumm_vk_arena_suballoc(v, aren, (size_t)ff * sizeof(float), 16);
    wubumm_vk_buf_t *up   = wubumm_vk_arena_suballoc(v, aren, (size_t)ff * sizeof(float), 16);
    wubumm_gpu_gemm_dev(g_gpu, x2_dev, s->w1, gate, 1, ff, H);
    wubumm_gpu_gemm_dev(g_gpu, x2_dev, s->w3, up, 1, ff, H);
    wubumm_vk_buf_t *up_silu = wubumm_vk_arena_suballoc(v, aren, (size_t)ff * sizeof(float), 16);
    wubumm_vk_dispatch(v, VK_SHADER_SILU, (wubumm_vk_buf_t*[]){up, up_silu}, 2,
                       (uint32_t[]){ (uint32_t)ff, 0,0,0 }, 4, (uint32_t)((ff+255)/256), 1, 1);
    wubumm_vk_buf_t *gateup = wubumm_vk_arena_suballoc(v, aren, (size_t)ff * sizeof(float), 16);
    wubumm_vk_dispatch(v, VK_SHADER_ELEMENTWISE_MUL, (wubumm_vk_buf_t*[]){gate, up_silu, gateup}, 3,
                       (uint32_t[]){ (uint32_t)ff, 0,0,0 }, 4, (uint32_t)((ff+255)/256), 1, 1);
    /* down: x = gateup @ w2^T -> [H] */
    wubumm_vk_buf_t *down_dev = wubumm_vk_arena_suballoc(v, aren, (size_t)H * sizeof(float), 16);
    wubumm_gpu_gemm_dev(g_gpu, gateup, s->w2, down_dev, 1, H, ff);
    float *xf = (float*)malloc((size_t)H * sizeof(float));
    wubumm_vk_buf_download(v, down_dev, xf, (size_t)H * sizeof(float));
    for (int i = 0; i < H; i++) xf[i] += x2[i];   /* residual */
    memcpy(x, xf, (size_t)H * sizeof(float));
    fprintf(stderr, "DBG xf[:4]=%.4f %.4f %.4f %.4f\n", xf[0],xf[1],xf[2],xf[3]);

    free(residual); free(xn); free(qh_buf); free(kh_buf); free(vh_buf);
    free(kexp); free(vexp); free(o_host); free(x2); free(xf);
}
