/*
 * wubumm_h3block.c — WuBuMM engine: MiniMax H3 transformer block.
 *
 * Matches diffusers MiniMaxH3TransformerBlock forward:
 *   shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = adaln_proj(SiLU(temb))
 *   norm1_x = RMSNorm1(x) * (1 + scale_msa[idx]) + shift_msa[idx]
 *   attn_out = Attention(QK_norm(norm1_x), rotary)
 *   x = x + gate_msa[idx] * attn_out
 *   norm2_x = RMSNorm2(x) * (1 + scale_mlp[idx]) + shift_mlp[idx]
 *   ff_out = SwiGLU(norm2_x): up=w1*x, gate=wgate*x, ff2(SiLU(gate)*up)
 *   x = x + gate_mlp[idx] * ff_out
 *
 * Pure C11 + AVX2, self-contained.
 */
#include "wubumm_h3block.h"
#include "wubumm_matmul.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MIN(a,b) ((a)<(b)?(a):(b))

struct wubumm_h3block {
    int hidden, heads, head_dim, inner, ffn_dim, te_dim;
    const float *to_q, *to_k, *to_v, *to_out;
    const float *nq_w, *nk_w;
    const float *ff1, *ff2, *ffg;
    const float *adaln_w, *adaln_b;
    const float *norm1_w, *norm2_w;
};

wubumm_h3block_t *wubumm_h3block_init(
    int hidden_size, int heads, int head_dim, int ffn_dim, int time_embed_dim,
    const float *to_q, const float *to_k, const float *to_v, const float *to_out,
    const float *norm_q_w, const float *norm_k_w,
    const float *ff_w1, const float *ff_w2, const float *ff_wgate,
    const float *adaln_w, const float *adaln_b,
    const float *norm1_w, const float *norm2_w)
{
    if (hidden_size<=0 || heads<=0 || head_dim<=0 || ffn_dim<=0 || time_embed_dim<=0)
        return NULL;
    wubumm_h3block_t *b = (wubumm_h3block_t*)calloc(1,sizeof(*b));
    if (!b) return NULL;
    b->hidden=hidden_size; b->heads=heads; b->head_dim=head_dim;
    b->inner=heads*head_dim; b->ffn_dim=ffn_dim; b->te_dim=time_embed_dim;
    b->to_q=to_q; b->to_k=to_k; b->to_v=to_v; b->to_out=to_out;
    b->nq_w=norm_q_w; b->nk_w=norm_k_w;
    b->ff1=ff_w1; b->ff2=ff_w2; b->ffg=ff_wgate;
    b->adaln_w=adaln_w; b->adaln_b=adaln_b;
    b->norm1_w=norm1_w; b->norm2_w=norm2_w;
    return b;
}

void wubumm_h3block_forward(wubumm_h3block_t *b, float *x,
                            const float *temb, const int *adaln_indices,
                            const float *rotary_cos, const float *rotary_sin,
                            int seq_len, int rotary_dim, float *scratch)
{
    if (!b || !x || !temb || !adaln_indices || !scratch) return;
    int H = b->hidden, IH = b->inner, HD = b->head_dim, FD = b->ffn_dim;
    int heads = b->heads;
    /* Scratch layout: q[seq,IH], k[seq,IH], v[seq,IH], scores[heads,seq,seq], attn_out[seq,IH] */
    float *q_buf = scratch;
    float *k_buf = q_buf + (size_t)seq_len * IH;
    float *v_buf = k_buf + (size_t)seq_len * IH;
    float *scores = v_buf + (size_t)seq_len * IH;
    float *attn_out = scores + (size_t)heads * seq_len * seq_len;
    float *norm_x = (float*)malloc((size_t)seq_len * H * sizeof(float));
    float *res = (float*)malloc((size_t)seq_len * H * sizeof(float));
    float *adaln = (float*)malloc((size_t)(6 * WUBUMM_H3_MODALITY_NUM * H) * sizeof(float));
    float *ff_tmp = (float*)malloc((size_t)seq_len * FD * sizeof(float));
    if (!norm_x || !res || !adaln || !ff_tmp){ free(norm_x);free(res);free(adaln);free(ff_tmp); return; }

    /* AdaLN: project SiLU(temb) -> 6 * MODALITY * hidden params */
    {
        float *silu_temb = (float*)malloc((size_t)b->te_dim * sizeof(float));
        int i, j;
        for (i = 0; i < b->te_dim; i++){
            float s = 1.0f / (1.0f + expf(-temb[i]));
            silu_temb[i] = temb[i] * s;
        }
        int nparams = 6 * WUBUMM_H3_MODALITY_NUM * H;
        for (i = 0; i < nparams; i++){
            double acc = b->adaln_b ? b->adaln_b[i] : 0.0;
            const float *wrow = b->adaln_w + (size_t)i * b->te_dim;
            for (j = 0; j < b->te_dim; j++) acc += (double)wrow[j] * silu_temb[j];
            adaln[i] = (float)acc;
        }
        free(silu_temb);
    }

    /* --- Attention branch --- */
    memcpy(res, x, (size_t)seq_len * H * sizeof(float));
    for (int s = 0; s < seq_len; s++){
        int idx = adaln_indices[s];
        const float *smsa  = adaln + (size_t)idx * 6 * H;       /* shift_msa  (0) */
        const float *gmsa  = adaln + (size_t)idx * 6 * H + 1*H; /* scale_msa  (1) */
        /* gate_msa (2) is applied at the to_out+residual step below */
        float *xi = x + (size_t)s * H;
        double ss = 0;
        for (int h = 0; h < H; h++) ss += (double)xi[h] * xi[h];
        float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
        for (int h = 0; h < H; h++){
            float val = xi[h] * inv * b->norm1_w[h];
            norm_x[(size_t)s * H + h] = val * (1.0f + gmsa[h]) + smsa[h];
        }
    }
    /* Q,K,V */
    for (int s = 0; s < seq_len; s++){
        wubumm_gemv_f32(b->to_q, norm_x + (size_t)s * H, q_buf + (size_t)s * IH, IH, H);
        wubumm_gemv_f32(b->to_k, norm_x + (size_t)s * H, k_buf + (size_t)s * IH, IH, H);
        wubumm_gemv_f32(b->to_v, norm_x + (size_t)s * H, v_buf + (size_t)s * IH, IH, H);
    }
    /* QK norm + rotary */
    for (int s = 0; s < seq_len; s++){
        for (int h = 0; h < heads; h++){
            float *qh = q_buf + (size_t)s * IH + (size_t)h * HD;
            float *kh = k_buf + (size_t)s * IH + (size_t)h * HD;
            double sq = 0, sk = 0;
            for (int d = 0; d < HD; d++){ sq += (double)qh[d]*qh[d]; sk += (double)kh[d]*kh[d]; }
            float inv_q = (float)(1.0/sqrt(sq/HD + 1e-5));
            float inv_k = (float)(1.0/sqrt(sk/HD + 1e-5));
            for (int d = 0; d < HD; d++){
                qh[d] = qh[d]*inv_q*b->nq_w[d];
                kh[d] = kh[d]*inv_k*b->nk_w[d];
            }
            if (rotary_cos && rotary_sin && rotary_dim > 0){
                int rd = MIN(rotary_dim, HD);
                for (int d = 0; d < rd/2; d++){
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
    /* Attention scores + softmax + weighted sum */
    {
        float scale = 1.0f / sqrtf((float)HD);
        for (int h = 0; h < heads; h++){
            float *Sh = scores + (size_t)h * seq_len * seq_len;
            for (int i = 0; i < seq_len; i++){
                const float *qi = q_buf + (size_t)i * IH + (size_t)h * HD;
                for (int j = 0; j < seq_len; j++){
                    const float *kj = k_buf + (size_t)j * IH + (size_t)h * HD;
                    double dot = 0;
                    for (int d = 0; d < HD; d++) dot += (double)qi[d] * kj[d];
                    Sh[(size_t)i * seq_len + j] = (float)dot * scale;
                }
            }
            for (int i = 0; i < seq_len; i++){
                float mx = -INFINITY;
                for (int j = 0; j < seq_len; j++){
                    float s = Sh[(size_t)i * seq_len + j];
                    if (s > mx) mx = s;
                }
                double sumexp = 0;
                for (int j = 0; j < seq_len; j++) sumexp += expf(Sh[(size_t)i*seq_len+j] - mx);
                float *oi = attn_out + (size_t)i * IH + (size_t)h * HD;
                memset(oi, 0, (size_t)HD * sizeof(float));
                for (int j = 0; j < seq_len; j++){
                    float a = (float)(expf(Sh[(size_t)i*seq_len+j] - mx) / sumexp);
                    const float *vj = v_buf + (size_t)j * IH + (size_t)h * HD;
                    for (int d = 0; d < HD; d++) oi[d] += a * vj[d];
                }
            }
        }
    }
    /* to_out + gate + residual */
    for (int s = 0; s < seq_len; s++){
        int idx = adaln_indices[s];
        const float *gate = adaln + (size_t)idx * 6 * H + 2*H;
        wubumm_gemv_f32(b->to_out, attn_out + (size_t)s * IH, norm_x, H, IH);
        float *xi = x + (size_t)s * H;
        for (int h = 0; h < H; h++) xi[h] = res[(size_t)s * H + h] + gate[h] * norm_x[h];
    }

    /* --- FFN branch (SwiGLU) --- */
    memcpy(res, x, (size_t)seq_len * H * sizeof(float));
    {
        float *gate_buf = (float*)malloc((size_t)FD * sizeof(float));
        for (int s = 0; s < seq_len; s++){
            int idx = adaln_indices[s];
            const float *smlp    = adaln + (size_t)idx * 6 * H + 3*H; /* shift_mlp  (3) */
            const float *gmlp    = adaln + (size_t)idx * 6 * H + 4*H; /* scale_mlp  (4) */
            const float *gmlp_gate = adaln + (size_t)idx * 6 * H + 5*H; /* gate_mlp (5) */
            float *xi = x + (size_t)s * H;
            double ss = 0;
            for (int h = 0; h < H; h++) ss += (double)xi[h] * xi[h];
            float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
            for (int h = 0; h < H; h++){
                float val = xi[h] * inv * b->norm2_w[h];
                norm_x[(size_t)s * H + h] = val * (1.0f + gmlp[h]) + smlp[h];
            }
            /* SwiGLU: up = w1*x (ff_tmp), gate = wgate*x (gate_buf), ff = SiLU(gate)*up */
            float *up = ff_tmp + (size_t)s * FD;
            wubumm_gemv_f32(b->ff1, norm_x + (size_t)s * H, up, FD, H);
            wubumm_gemv_f32(b->ffg, norm_x + (size_t)s * H, gate_buf, FD, H);
            for (int f = 0; f < FD; f++){
                float g = gate_buf[f];
                float silu_g = g / (1.0f + expf(-g));
                up[f] *= silu_g;
            }
            /* ff2: out = w2 * (SiLU(gate)*up) -> norm_x as output */
            wubumm_gemv_f32(b->ff2, up, norm_x + (size_t)s * H, H, FD);
            for (int h = 0; h < H; h++){
                x[(size_t)s*H+h] = res[(size_t)s*H+h] + gmlp_gate[h] * norm_x[(size_t)s*H+h];
            }
        }
        free(gate_buf);
    }

    free(norm_x); free(res); free(adaln); free(ff_tmp);
}

void wubumm_h3block_close(wubumm_h3block_t *b){ free(b); }
