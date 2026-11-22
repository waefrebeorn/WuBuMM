/*
 * wubumm_h3block_vsa.c — H3 transformer block with VSA sparse attention.
 *
 * Based on wubumm_h3block.c (verified, cosine=1.0 vs reference).
 * Replaces the O(seq²) QK^T softmax dense attention (lines 141-172)
 * with our C11 VSA-H3 kernel: two-stage coarse cube pool + fine block-sparse.
 *
 * Everything else (AdaLN, QK-norm, rotary, FFN SwiGLU) is identical.
 */
#include "wubumm_h3block_vsa.h"
#include "wubumm_matmul.h"
#include "vsa_h3_kernel.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef __x86_64__
#include <xmmintrin.h>
#endif

/* FTZ+DAZ init (idempotent) */
static void init_ftz(void) {
#ifdef __x86_64__
    _mm_setcsr(_mm_getcsr() | (1u << 15) | (1u << 6));
#endif
}

#define MODALITY 3
#define MIN(a,b) ((a)<(b)?(a):(b))

struct wubumm_h3block_vsa {
    int hidden, heads, head_dim, inner, ffn_dim, te_dim;
    const float *to_q, *to_k, *to_v, *to_out;
    const float *nq_w, *nk_w;
    const float *ff1, *ff2, *ffg;
    const float *adaln_w, *adaln_b;
    const float *norm1_w, *norm2_w;
    /* VSA state */
    vsa_state_t vsa;
    vsa_config_t vsa_cfg;
};

wubumm_h3block_vsa_t *wubumm_h3block_vsa_init(
    int hidden_size, int heads, int head_dim, int ffn_dim, int time_embed_dim,
    const float *to_q, const float *to_k, const float *to_v, const float *to_out,
    const float *norm_q_w, const float *norm_k_w,
    const float *ff_w1, const float *ff_w2, const float *ff_wgate,
    const float *adaln_w, const float *adaln_b,
    const float *norm1_w, const float *norm2_w,
    int vsa_tile_size, float vsa_sparsity)
{
    if (hidden_size<=0 || heads<=0 || head_dim<=0 || ffn_dim<=0 || time_embed_dim<=0)
        return NULL;
    init_ftz();
    wubumm_h3block_vsa_t *b = (wubumm_h3block_vsa_t*)calloc(1,sizeof(*b));
    if (!b) return NULL;
    b->hidden=hidden_size; b->heads=heads; b->head_dim=head_dim;
    b->inner=heads*head_dim; b->ffn_dim=ffn_dim; b->te_dim=time_embed_dim;
    b->to_q=to_q; b->to_k=to_k; b->to_v=to_v; b->to_out=to_out;
    b->nq_w=norm_q_w; b->nk_w=norm_k_w;
    b->ff1=ff_w1; b->ff2=ff_w2; b->ffg=ff_wgate;
    b->adaln_w=adaln_w; b->adaln_b=adaln_b;
    b->norm1_w=norm1_w; b->norm2_w=norm2_w;

    /* Initialize VSA sparse attention */
    b->vsa_cfg.tile_size = vsa_tile_size > 0 ? vsa_tile_size : 64;
    b->vsa_cfg.cube_t = 4; b->vsa_cfg.cube_h = 4; b->vsa_cfg.cube_w = 4;
    b->vsa_cfg.num_heads = heads;
    b->vsa_cfg.head_dim = head_dim;
    b->vsa_cfg.seq_len = 0; /* set per-forward */
    b->vsa_cfg.batch_size = 1;
    b->vsa_cfg.sparsity = vsa_sparsity > 0 ? vsa_sparsity : 0.9f;
    b->vsa_cfg.scale = 1.0f / sqrtf((float)head_dim);
    b->vsa_cfg.top_k_cubes = 1;
    vsa_init(&b->vsa, &b->vsa_cfg);

    return b;
}

void wubumm_h3block_vsa_forward(wubumm_h3block_vsa_t *b, float *x,
                                const float *temb, const int *adaln_indices,
                                const float *rotary_cos, const float *rotary_sin,
                                int seq_len, int rotary_dim, float *scratch)
{
    if (!b || !x || !temb || !adaln_indices || !scratch) return;
    int H = b->hidden, IH = b->inner, HD = b->head_dim;
    int heads = b->heads, FD = b->ffn_dim;

    /* Update VSA seq_len for this forward pass (reallocate if needed) */
    if (b->vsa.config.seq_len != seq_len) {
        b->vsa.config.seq_len = seq_len;
        /* The init-time cfg still had seq_len=0; re-init with the real length
         * or vsa_forward writes into zero-sized scratch and segfaults. */
        b->vsa_cfg.seq_len = seq_len;
        vsa_free(&b->vsa);
        vsa_init(&b->vsa, &b->vsa_cfg);
    }

    float *norm_x = (float*)malloc((size_t)seq_len * H * sizeof(float));
    float *res    = (float*)malloc((size_t)seq_len * H * sizeof(float));
    float *adaln  = (float*)malloc((size_t)(6 * MODALITY * H) * sizeof(float));
    float *ff_tmp = (float*)malloc((size_t)seq_len * FD * sizeof(float));
    if (!norm_x || !res || !adaln || !ff_tmp) goto cleanup;

    /* Compute AdaLN modulation parameters */
    for (int i = 0; i < 6 * MODALITY * H; i++) {
        double acc = b->adaln_b ? b->adaln_b[i] : 0.0;
        if (b->adaln_w) {
            const float *wrow = b->adaln_w + (size_t)i * b->te_dim;
            /* SPEC: AdalnProj applies SiLU to t_emb before the linear.
             * Dense wubumm_h3block.c does this; VSA used raw temb, so every
             * modulation parameter was wrong. */
            for (int t = 0; t < b->te_dim; t++) {
                double tv = (double)temb[t];
                double sv = tv / (1.0 + exp(-tv));
                acc += sv * (double)wrow[t];
            }
        }
        adaln[i] = (float)acc;
    }

    /* --- Attention branch (VSA sparse) --- */
    memcpy(res, x, (size_t)seq_len * H * sizeof(float));
    for (int s = 0; s < seq_len; s++) {
        int idx = adaln_indices[s];
        const float *smsa = adaln + (size_t)idx * 6 * H;
        const float *gmsa = adaln + (size_t)idx * 6 * H + 1*H;
        float *xi = x + (size_t)s * H;
        double ss = 0;
        for (int h = 0; h < H; h++) ss += (double)xi[h] * xi[h];
        float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
        for (int h = 0; h < H; h++)
            norm_x[(size_t)s * H + h] = xi[h] * inv * b->norm1_w[h] * (1.0f + gmsa[h]) + smsa[h];
    }

    /* QKV projections using GEMV: q[seq,IH] = norm_x[seq,H] x to_q[IH,H]^T */
    float *q_buf = (float*)malloc((size_t)seq_len * IH * sizeof(float));
    float *k_buf = (float*)malloc((size_t)seq_len * IH * sizeof(float));
    float *v_buf = (float*)malloc((size_t)seq_len * IH * sizeof(float));
    if (!q_buf || !k_buf || !v_buf) { free(q_buf);free(k_buf);free(v_buf); goto cleanup; }

    for (int s = 0; s < seq_len; s++) {
        wubumm_gemv_f32(b->to_q, norm_x + (size_t)s * H, q_buf + (size_t)s * IH, IH, H);
        wubumm_gemv_f32(b->to_k, norm_x + (size_t)s * H, k_buf + (size_t)s * IH, IH, H);
        wubumm_gemv_f32(b->to_v, norm_x + (size_t)s * H, v_buf + (size_t)s * IH, IH, H);
    }

    /* QK norm + rotary (same as dense block) */
    for (int s = 0; s < seq_len; s++) {
        for (int h = 0; h < heads; h++) {
            float *qh = q_buf + (size_t)s * IH + (size_t)h * HD;
            float *kh = k_buf + (size_t)s * IH + (size_t)h * HD;
            double sq = 0, sk = 0;
            for (int d = 0; d < HD; d++) { sq += (double)qh[d]*qh[d]; sk += (double)kh[d]*kh[d]; }
            float inv_q = (float)(1.0/sqrt(sq/HD + 1e-5));
            float inv_k = (float)(1.0/sqrt(sk/HD + 1e-5));
            for (int d = 0; d < HD; d++) {
                qh[d] = qh[d]*inv_q*b->nq_w[d];
                kh[d] = kh[d]*inv_k*b->nk_w[d];
            }
            if (rotary_cos && rotary_sin && rotary_dim > 0) {
                int rd = MIN(rotary_dim, HD);
                for (int d = 0; d < rd/2; d++) {
                    float cr = rotary_cos[(size_t)s * rotary_dim + d];
                    float sn = rotary_sin[(size_t)s * rotary_dim + d];
                    float q0 = qh[d], q1 = qh[d + rd/2];
                    qh[d] = q0*cr - q1*sn; qh[d+rd/2] = q0*sn + q1*cr;
                    float k0 = kh[d], k1 = kh[d + rd/2];
                    kh[d] = k0*cr - k1*sn; kh[d+rd/2] = k0*sn + k1*cr;
                }
            }
        }
    }

    /* === VSA SPARSE ATTENTION (replaces dense QK^T softmax) === */
    float *attn_out = (float*)malloc((size_t)seq_len * IH * sizeof(float));
    if (!attn_out) { free(q_buf);free(k_buf);free(v_buf); goto cleanup; }

    /* For seq_len < tile_elems, VSA degenerates to dense — just use dense */
    if (seq_len < b->vsa_cfg.tile_size) {
        /* Dense fallback for short sequences */
        float scale = 1.0f / sqrtf((float)HD);
        /* Pre-allocate per-head buffers (single malloc) */
        float *Sh = (float*)malloc((size_t)seq_len * seq_len * sizeof(float));
        float *qh_buf = (float*)malloc((size_t)seq_len * HD * sizeof(float));
        float *kh_buf = (float*)malloc((size_t)seq_len * HD * sizeof(float));
        float *vh_buf = (float*)malloc((size_t)seq_len * HD * sizeof(float));
        float *oh_buf = (float*)malloc((size_t)seq_len * HD * sizeof(float));

        for (int h = 0; h < heads; h++) {
            /* FIX: head h lives at [s*IH + h*HD] in token-major q/k/v/attn_out.
             * The old code used q_buf+h*HD and wrote to attn_out+h*HD, which
             * mixed tokens and heads and all heads overwrote each other. */
            for (int s = 0; s < seq_len; s++) {
                memcpy(qh_buf + (size_t)s * HD, q_buf + (size_t)s * IH + (size_t)h * HD, HD * sizeof(float));
                memcpy(kh_buf + (size_t)s * HD, k_buf + (size_t)s * IH + (size_t)h * HD, HD * sizeof(float));
                memcpy(vh_buf + (size_t)s * HD, v_buf + (size_t)s * IH + (size_t)h * HD, HD * sizeof(float));
            }
            for (int i = 0; i < seq_len; i++)
                for (int j = 0; j < seq_len; j++) {
                    double dot = 0;
                    for (int d = 0; d < HD; d++) dot += (double)qh_buf[i*HD+d] * kh_buf[j*HD+d];
                    Sh[i*seq_len+j] = (float)dot * scale;
                }
            for (int i = 0; i < seq_len; i++) {
                float mx = -INFINITY;
                for (int j = 0; j < seq_len; j++) if (Sh[i*seq_len+j] > mx) mx = Sh[i*seq_len+j];
                double sumexp = 0;
                for (int j = 0; j < seq_len; j++) sumexp += expf(Sh[i*seq_len+j] - mx);
                memset(oh_buf + (size_t)i * HD, 0, HD * sizeof(float));
                for (int j = 0; j < seq_len; j++) {
                    float a = (float)(expf(Sh[i*seq_len+j] - mx) / sumexp);
                    for (int d = 0; d < HD; d++) oh_buf[i*HD+d] += a * vh_buf[j*HD+d];
                }
            }
            for (int s = 0; s < seq_len; s++)
                memcpy(attn_out + (size_t)s * IH + (size_t)h * HD, oh_buf + (size_t)s * HD, HD * sizeof(float));
        }
        free(Sh); free(qh_buf); free(kh_buf); free(vh_buf); free(oh_buf);
    } else {
        /* Full VSA for long sequences */
        int tile_elems = b->vsa_cfg.cube_t * b->vsa_cfg.cube_h * b->vsa_cfg.cube_w;
        int n_tiles = (seq_len + tile_elems - 1) / tile_elems;
        int seq_padded = n_tiles * tile_elems;

        /* Pre-allocate once (reuse across heads) */
        float *qh_buf = (float*)malloc((size_t)seq_padded * HD * sizeof(float));
        float *kh_buf = (float*)malloc((size_t)seq_padded * HD * sizeof(float));
        float *vh_buf = (float*)malloc((size_t)seq_padded * HD * sizeof(float));
        float *oh_buf = (float*)malloc((size_t)seq_padded * HD * sizeof(float));

        for (int h = 0; h < heads; h++) {
            if (!qh_buf || !kh_buf || !vh_buf || !oh_buf) break;
            /* Copy head data, zero-pad to seq_padded */
            for (int s = 0; s < seq_len; s++) {
                memcpy(qh_buf + (size_t)s * HD, q_buf + (size_t)s * IH + (size_t)h * HD, HD * sizeof(float));
                memcpy(kh_buf + (size_t)s * HD, k_buf + (size_t)s * IH + (size_t)h * HD, HD * sizeof(float));
                memcpy(vh_buf + (size_t)s * HD, v_buf + (size_t)s * IH + (size_t)h * HD, HD * sizeof(float));
            }
            memset(qh_buf + (size_t)seq_len * HD, 0, (size_t)(seq_padded - seq_len) * HD * sizeof(float));
            memset(kh_buf + (size_t)seq_len * HD, 0, (size_t)(seq_padded - seq_len) * HD * sizeof(float));
            memset(vh_buf + (size_t)seq_len * HD, 0, (size_t)(seq_padded - seq_len) * HD * sizeof(float));
            /* Caller feeds ONE head at a time; vsa_forward_ref loops
             * cfg.num_heads (56), reading 56x past these per-head buffers. */
            int saved_heads = b->vsa.config.num_heads;
            b->vsa.config.num_heads = 1;
            vsa_forward(&b->vsa, qh_buf, kh_buf, vh_buf, oh_buf, seq_padded, 1);
            b->vsa.config.num_heads = saved_heads;
            /* Copy back (only seq_len elements) */
            for (int s = 0; s < seq_len; s++)
                memcpy(attn_out + (size_t)s * IH + (size_t)h * HD, oh_buf + (size_t)s * HD, HD * sizeof(float));
        }
        free(qh_buf); free(kh_buf); free(vh_buf); free(oh_buf);
    }

    /* to_out + gate + residual (same as dense block) */
    for (int s = 0; s < seq_len; s++) {
        int idx = adaln_indices[s];
        const float *gate = adaln + (size_t)idx * 6 * H + 2*H;
        wubumm_gemv_f32(b->to_out, attn_out + (size_t)s * IH, norm_x, H, IH);
        float *xi = x + (size_t)s * H;
        for (int h = 0; h < H; h++) xi[h] = res[(size_t)s * H + h] + gate[h] * norm_x[h];
    }
    free(q_buf); free(k_buf); free(v_buf); free(attn_out);

    /* --- FFN branch (SwiGLU, identical to dense block) --- */
    memcpy(res, x, (size_t)seq_len * H * sizeof(float));
    {
        float *gate_buf = (float*)malloc((size_t)FD * sizeof(float));
        for (int s = 0; s < seq_len; s++) {
            int idx = adaln_indices[s];
            const float *smlp    = adaln + (size_t)idx * 6 * H + 3*H;
            const float *gmlp    = adaln + (size_t)idx * 6 * H + 4*H;
            const float *gmlp_gate = adaln + (size_t)idx * 6 * H + 5*H;
            float *xi = x + (size_t)s * H;
            double ss = 0;
            for (int h = 0; h < H; h++) ss += (double)xi[h] * xi[h];
            float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
            for (int h = 0; h < H; h++) {
                float val = xi[h] * inv * b->norm2_w[h];
                norm_x[(size_t)s * H + h] = val * (1.0f + gmlp[h]) + smlp[h];
            }
            float *up = ff_tmp + (size_t)s * FD;
            wubumm_gemv_f32(b->ff1, norm_x + (size_t)s * H, up, FD, H);
            wubumm_gemv_f32(b->ffg, norm_x + (size_t)s * H, gate_buf, FD, H);
            for (int f = 0; f < FD; f++) {
                float g = gate_buf[f];
                float silu_g = g / (1.0f + expf(-g));
                up[f] *= silu_g;
            }
            wubumm_gemv_f32(b->ff2, up, norm_x + (size_t)s * H, H, FD);
            for (int h = 0; h < H; h++)
                x[(size_t)s*H+h] = res[(size_t)s*H+h] + gmlp_gate[h] * norm_x[(size_t)s*H+h];
        }
        free(gate_buf);
    }

cleanup:
    free(norm_x); free(res); free(adaln); free(ff_tmp);
}

void wubumm_h3block_vsa_close(wubumm_h3block_vsa_t *b) {
    if (!b) return;
    vsa_free(&b->vsa);
    free(b);
}

void wubumm_h3block_vsa_reweight(wubumm_h3block_vsa_t *b,
    const float *to_q, const float *to_k, const float *to_v, const float *to_out,
    const float *norm_q_w, const float *norm_k_w,
    const float *ff_w1, const float *ff_w2, const float *ff_wgate,
    const float *adaln_w, const float *adaln_b,
    const float *norm1_w, const float *norm2_w)
{
    if (!b) return;
    b->to_q = to_q; b->to_k = to_k; b->to_v = to_v; b->to_out = to_out;
    b->nq_w = norm_q_w; b->nk_w = norm_k_w;
    b->ff1 = ff_w1; b->ff2 = ff_w2; b->ffg = ff_wgate;
    b->adaln_w = adaln_w; b->adaln_b = adaln_b;
    b->norm1_w = norm1_w; b->norm2_w = norm2_w;
}
