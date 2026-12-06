/*
 * wubumm_qwen3_gpu.c — GPU-accelerated Qwen3 block forward.
 * Per-layer cached weights + KV. CPU attention (GPU shader has layer-0 bug).
 */
#include "wubumm_qwen3.h"
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"
#include "wubumm_rmsnorm.h"
#include "wubumm_matmul.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int g_enabled = 0;
static wubumm_gpu_t *g_gpu = NULL;

void wubumm_qwen3_gpu_enable(void) { g_enabled = 1; }
int  wubumm_qwen3_gpu_enabled(void) { return g_enabled; }
void wubumm_qwen3_gpu_set_gpu(void *g) { g_gpu = (wubumm_gpu_t*)g; }

static wubumm_vk_ctx_t *vk(void) { return g_gpu ? wubumm_gpu_get_vk(g_gpu) : NULL; }

typedef struct {
    wubumm_qwen3_t *blk;
    int H, qh, kvh, hd, ff, max_ctx, has_qk;
    float rope_base;
    wubumm_vk_buf_t *wq, *wk, *wv, *wo, *w1, *w3, *w2, *n1, *n2, *qn, *kn;
    float *gq_host, *gk_host, *gv_host;
    int klen;
} gpu_blk_t;

static gpu_blk_t **g_st = NULL;
static int g_nst = 0, g_cap = 0;

static wubumm_vk_buf_t *up_w(const void *src, long nelem, int bf16) {
    wubumm_vk_ctx_t *v = vk();
    if (!v) return NULL;
    float *tmp = malloc((size_t)nelem * sizeof(float));
    if (!tmp) return NULL;
    if (bf16) wubumm_bf16_to_f32_row((const uint16_t*)src, tmp, nelem);
    else memcpy(tmp, src, (size_t)nelem * sizeof(float));
    wubumm_vk_buf_t *buf = wubumm_vk_buf_create(v, (size_t)nelem * sizeof(float), 0);
    if (buf) wubumm_vk_buf_upload(v, buf, tmp, (size_t)nelem * sizeof(float));
    free(tmp);
    return buf;
}

static gpu_blk_t *get_state(wubumm_qwen3_t *blk) {
    for (int i = 0; i < g_nst; i++) if (g_st[i] && g_st[i]->blk == blk) return g_st[i];
    if (g_nst >= g_cap) { g_cap = g_cap ? g_cap * 2 : 36; g_st = realloc(g_st, (size_t)g_cap * sizeof(gpu_blk_t*)); }
    gpu_blk_t *s = calloc(1, sizeof(gpu_blk_t));
    if (!s) return NULL;
    wubumm_qwen3_wview_t vw;
    wubumm_qwen3_get_view(blk, &vw);
    s->blk = blk; s->H = vw.hidden; s->qh = vw.n_q_heads; s->kvh = vw.n_kv_heads;
    s->hd = vw.head_dim; s->ff = vw.ffn; s->has_qk = vw.has_qk_norm; s->rope_base = vw.rope_base;
    s->max_ctx = 512; /* enough for music gen (78 tokens), saves VRAM */
    long qhd = (long)s->qh * s->hd, khd = (long)s->kvh * s->hd;
    s->wq = up_w(vw.wq, qhd * s->H, vw.bf16);
    s->wk = up_w(vw.wk, khd * s->H, vw.bf16);
    s->wv = up_w(vw.wv, khd * s->H, vw.bf16);
    s->wo = up_w(vw.wo, (long)s->H * qhd, vw.bf16);
    s->w1 = up_w(vw.w1, (long)s->ff * s->H, vw.bf16);
    s->w3 = up_w(vw.w3, (long)s->ff * s->H, vw.bf16);
    s->w2 = up_w(vw.w2, (long)s->H * s->ff, vw.bf16);
    s->n1 = up_w(vw.n1, s->H, vw.bf16);
    s->n2 = up_w(vw.n2, s->H, vw.bf16);
    s->gq_host = calloc((size_t)s->max_ctx * qhd, sizeof(float));
    s->gk_host = calloc((size_t)s->max_ctx * khd, sizeof(float));
    s->gv_host = calloc((size_t)s->max_ctx * khd, sizeof(float));
    /* Check for alloc failure */
    if (!s->wq||!s->wk||!s->wv||!s->wo||!s->w1||!s->w3||!s->w2||!s->n1||!s->n2||
        !s->gq_host||!s->gk_host||!s->gv_host) {
        fprintf(stderr, "GPU: layer alloc failed (VRAM?), falling back to CPU\n");
        return NULL;
    }
    s->klen = 0;
    g_st[g_nst++] = s;
    return s;
}

static void rope_apply(float *v, int dim, int pos, float base) {
    int half = dim / 2;
    for (int i = 0; i < half; i++) {
        float freq = 1.0f / powf(base, 2.0f * (float)i / (float)dim);
        float angle = (float)pos * freq;
        float c = cosf(angle), sn = sinf(angle);
        float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * sn;
        v[i + half] = x0 * sn + x1 * c;
    }
}

void wubumm_qwen3_forward_gpu(wubumm_qwen3_t *blk, float *x, int pos) {
    if (!g_enabled || !g_gpu || !wubumm_gpu_available(g_gpu)) {
        wubumm_qwen3_forward(blk, x, pos); return;
    }
    gpu_blk_t *s = get_state(blk);
    if (!s) { wubumm_qwen3_forward(blk, x, pos); return; }
    wubumm_vk_ctx_t *v = vk();
    int H = s->H, qh = s->qh, kvh = s->kvh, hd = s->hd, ff = s->ff;
    long qhd = (long)qh * hd, khd = (long)kvh * hd;

    float *residual = malloc((size_t)H * sizeof(float));
    memcpy(residual, x, (size_t)H * sizeof(float));

    /* Pre-norm */
    float *xn = malloc((size_t)H * sizeof(float));
    memcpy(xn, x, (size_t)H * sizeof(float));
    float *n1h = malloc((size_t)H * sizeof(float));
    wubumm_vk_buf_download(v, s->n1, n1h, (size_t)H * sizeof(float));
    wubumm_rmsnorm(xn, n1h, H, 1e-6f);
    free(n1h);

    /* Q/K/V GEMMs */
    wubumm_vk_buf_t *xn_dev = wubumm_vk_buf_create(v, (size_t)H * sizeof(float), 0);
    wubumm_vk_buf_upload(v, xn_dev, xn, (size_t)H * sizeof(float));
    wubumm_vk_buf_t *q_dev = wubumm_vk_buf_create(v, qhd * sizeof(float), 0);
    wubumm_vk_buf_t *k_dev = wubumm_vk_buf_create(v, khd * sizeof(float), 0);
    wubumm_vk_buf_t *v_dev = wubumm_vk_buf_create(v, khd * sizeof(float), 0);
    wubumm_gpu_gemm_dev(g_gpu, xn_dev, s->wq, q_dev, 1, qhd, H);
    wubumm_gpu_gemm_dev(g_gpu, xn_dev, s->wk, k_dev, 1, khd, H);
    wubumm_gpu_gemm_dev(g_gpu, xn_dev, s->wv, v_dev, 1, khd, H);
    wubumm_vk_buf_destroy(v, xn_dev);

    /* Download Q/K/V */
    float *qh_buf = malloc(qhd * sizeof(float));
    float *kh_buf = malloc(khd * sizeof(float));
    float *vh_buf = malloc(khd * sizeof(float));
    wubumm_vk_buf_download(v, q_dev, qh_buf, qhd * sizeof(float));
    wubumm_vk_buf_download(v, k_dev, kh_buf, khd * sizeof(float));
    wubumm_vk_buf_download(v, v_dev, vh_buf, khd * sizeof(float));
    wubumm_vk_buf_destroy(v, q_dev);
    wubumm_vk_buf_destroy(v, k_dev);
    wubumm_vk_buf_destroy(v, v_dev);

    /* RoPE */
    for (int h = 0; h < qh; h++) rope_apply(qh_buf + (size_t)h*hd, hd, pos, s->rope_base);
    for (int h = 0; h < kvh; h++) rope_apply(kh_buf + (size_t)h*hd, hd, pos, s->rope_base);

    /* KV cache */
    s->klen = pos + 1;
    memcpy(s->gq_host + (size_t)pos * qhd, qh_buf, qhd * sizeof(float));
    memcpy(s->gk_host + (size_t)pos * khd, kh_buf, khd * sizeof(float));
    memcpy(s->gv_host + (size_t)pos * khd, vh_buf, khd * sizeof(float));

    /* Attention on CPU */
    float *attn_out = calloc((size_t)qhd, sizeof(float));
    {
        float scale = 1.0f / sqrtf((float)hd);
        float *q_cur = s->gq_host + (size_t)pos * qhd;
        float *scores = malloc((size_t)(pos + 1) * sizeof(float));
        for (int h = 0; h < qh; h++) {
            int g = h / (qh / kvh);
            float *qh = q_cur + (size_t)h * hd;
            /* scores: pos+1 floats, allocated once above */
            float mx = -1e30f;
            for (int t = 0; t <= pos; t++) {
                float *kt = s->gk_host + (size_t)t * khd + (size_t)g * hd;
                float dot = 0;
                for (int d = 0; d < hd; d++) dot += qh[d] * kt[d];
                scores[t] = dot * scale;
                if (scores[t] > mx) mx = scores[t];
            }
            float su = 0;
            for (int t = 0; t <= pos; t++) { scores[t] = expf(scores[t] - mx); su += scores[t]; }
            float inv = 1.0f / su;
            for (int d = 0; d < hd; d++) {
                float acc = 0;
                for (int t = 0; t <= pos; t++) {
                    float *vt = s->gv_host + (size_t)t * khd + (size_t)g * hd;
                    acc += scores[t] * inv * vt[d];
                }
                attn_out[(size_t)h * hd + d] = acc;
            }
        }
        free(scores);
    }

    /* Wo GEMM */
    wubumm_vk_buf_t *attn_dev = wubumm_vk_buf_create(v, qhd * sizeof(float), 0);
    wubumm_vk_buf_upload(v, attn_dev, attn_out, qhd * sizeof(float));
    wubumm_vk_buf_t *ao_dev = wubumm_vk_buf_create(v, (size_t)H * sizeof(float), 0);
    wubumm_gpu_gemm_dev(g_gpu, attn_dev, s->wo, ao_dev, 1, H, qhd);
    float *x2 = malloc((size_t)H * sizeof(float));
    wubumm_vk_buf_download(v, ao_dev, x2, (size_t)H * sizeof(float));
    wubumm_vk_buf_destroy(v, attn_dev);
    wubumm_vk_buf_destroy(v, ao_dev);
    for (int i = 0; i < H; i++) x2[i] += residual[i];

    /* FFN pre-norm */
    float *n2h = malloc((size_t)H * sizeof(float));
    wubumm_vk_buf_download(v, s->n2, n2h, (size_t)H * sizeof(float));
    wubumm_rmsnorm(x2, n2h, H, 1e-6f);
    free(n2h);

    /* FFN GEMMs */
    wubumm_vk_buf_t *x2_dev = wubumm_vk_buf_create(v, (size_t)H * sizeof(float), 0);
    wubumm_vk_buf_upload(v, x2_dev, x2, (size_t)H * sizeof(float));
    wubumm_vk_buf_t *gate = wubumm_vk_buf_create(v, (size_t)ff * sizeof(float), 0);
    wubumm_vk_buf_t *up = wubumm_vk_buf_create(v, (size_t)ff * sizeof(float), 0);
    wubumm_gpu_gemm_dev(g_gpu, x2_dev, s->w1, gate, 1, ff, H);
    wubumm_gpu_gemm_dev(g_gpu, x2_dev, s->w3, up, 1, ff, H);
    wubumm_vk_buf_destroy(v, x2_dev);

    /* SiLU + mul */
    wubumm_vk_buf_t *up_silu = wubumm_vk_buf_create(v, (size_t)ff * sizeof(float), 0);
    wubumm_vk_dispatch(v, VK_SHADER_SILU, (wubumm_vk_buf_t*[]){up, up_silu}, 2,
                       (uint32_t[]){(uint32_t)ff, 0,0,0}, 4, (uint32_t)((ff+255)/256), 1, 1);
    wubumm_vk_buf_t *gateup = wubumm_vk_buf_create(v, (size_t)ff * sizeof(float), 0);
    wubumm_vk_dispatch(v, VK_SHADER_ELEMENTWISE_MUL, (wubumm_vk_buf_t*[]){gate, up_silu, gateup}, 3,
                       (uint32_t[]){(uint32_t)ff, 0,0,0}, 4, (uint32_t)((ff+255)/256), 1, 1);
    wubumm_vk_buf_destroy(v, gate);
    wubumm_vk_buf_destroy(v, up);
    wubumm_vk_buf_destroy(v, up_silu);

    /* Down GEMM */
    wubumm_vk_buf_t *down_dev = wubumm_vk_buf_create(v, (size_t)H * sizeof(float), 0);
    wubumm_gpu_gemm_dev(g_gpu, gateup, s->w2, down_dev, 1, H, ff);
    wubumm_vk_buf_destroy(v, gateup);
    float *xf = malloc((size_t)H * sizeof(float));
    wubumm_vk_buf_download(v, down_dev, xf, (size_t)H * sizeof(float));
    wubumm_vk_buf_destroy(v, down_dev);
    for (int i = 0; i < H; i++) xf[i] += x2[i];
    memcpy(x, xf, (size_t)H * sizeof(float));

    free(residual); free(xn); free(qh_buf); free(kh_buf); free(vh_buf);
    free(attn_out); free(x2); free(xf);
}
