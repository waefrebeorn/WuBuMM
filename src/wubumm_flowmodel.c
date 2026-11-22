/*
 * wubumm_flowmodel.c — WuBuMM engine: FULL MiniMax Music3 flow-matching
 * transformer (the 2.4B denoiser), sequence-level, 36 blocks.
 *
 * Matches diffusers MiniMaxMusic3Transformer1DModel forward EXACTLY:
 *   1. cat([latent(128), zeros(128), condition(2048)], channels) -> [1,2304,L]
 *   2. preprocess_conv (1x1) + residual
 *   3. transpose -> [L, 2304]
 *   4. temb = time_embed(time_proj(timestep))           -> [2048]
 *   5. proj_in [2304->2048]                              -> [L, 2048]
 *   6. prepend temb as token 0                           -> [L+1, 2048]
 *   7. 36 blocks: norm1->MHA(rotary)->add; norm2->gated FFN->add
 *   8. drop token 0 -> proj_out [2048->128]              -> [L, 128]
 *   9. transpose -> [1,128,L]; postprocess_conv (1x1) + residual
 *
 * Gating (from source): gate_states, gate = ff_in(x).chunk(2);
 *   out = gate_states * silu(gate). First half raw, second half SiLU.
 * Full MHA (to_k/to_v = [2048,2048] = 32 heads x 64, NOT GQA).
 * Partial rotary: only first rotary_dim (32) of each head rotate.
 *
 * DESIGN: structural weights (preprocess, time_embed, proj_in, proj_out,
 * postprocess) are ALWAYS F32. Only per-block Q/K/V/out/FFN weights use
 * BF16 (the 9 GB), loaded as uint16 and fed to wubumm_gemv_bf16_mt.
 *
 * Pure C11 + AVX2, self-contained.
 */
#include "wubumm_flowmodel.h"
#include "wubumm_matmul.h"
#include "wubumm_folded.h"
#include "wubumm_fused.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---- helpers ---- */

/* full (non-causal) sequence MHA. q/k/v/attn_out are [len, heads*head_dim]
 * (token-major). scores workspace [heads, len, len]. */
static void seq_attention(const float *q, const float *k, const float *v,
                          float *scores, float *attn_out,
                          int len, int heads, int head_dim, float scale)
{
    const int d = heads * head_dim;
    int h, i, j, c;
    for (h=0; h<heads; h++){
        float *S = scores + (size_t)h*len*len;
        for (i=0; i<len; i++){
            const float *qi = q + (size_t)i*d + (size_t)h*head_dim;
            for (j=0; j<len; j++){
                const float *kj = k + (size_t)j*d + (size_t)h*head_dim;
                double s=0;
                for (c=0; c<head_dim; c++) s += (double)qi[c]*(double)kj[c];
                S[(size_t)i*len + j] = (float)s*scale;
            }
        }
    }
    for (h=0; h<heads; h++){
        const float *S = scores + (size_t)h*len*len;
        for (i=0; i<len; i++){
            float mx=-INFINITY;
            for (j=0;j<len;j++){ float s=S[(size_t)i*len+j]; if(s>mx)mx=s; }
            double sumexp=0;
            for (j=0;j<len;j++) sumexp += expf(S[(size_t)i*len+j]-mx);
            float *oi = attn_out + (size_t)i*d + (size_t)h*head_dim;
            memset(oi, 0, (size_t)head_dim*sizeof(float));
            for (j=0;j<len;j++){
                float a = (float)(expf(S[(size_t)i*len+j]-mx)/sumexp);
                const float *vj = v + (size_t)j*d + (size_t)h*head_dim;
                for (c=0;c<head_dim;c++) oi[c] += a*vj[c];
            }
        }
    }
}

/* Use the AVX2 RMSNorm from wubumm_rmsnorm instead of scalar layernorm.
 * The flowmodel's layernorm is equivalent to RMSNorm with mean subtraction. */
static void layernorm(float *x, const float *w, const float *b, int d, float eps){
    /* Standard layernorm: subtract mean, divide by std, scale+shift */
    double mean=0,var=0;
    int i;
    for (i=0;i<d;i++) mean+=x[i];
    mean/=d;
    for (i=0;i<d;i++){ double t=x[i]-mean; var+=t*t; }
    var/=d;
    float inv=1.0f/sqrtf((float)var+eps);
    for (i=0;i<d;i++) x[i]=(float)((x[i]-mean)*inv)*w[i]+b[i];
}

/* Apply partial rotary to q/k in place, token-major [len, heads*head_dim]. */
static void partial_rotary(float *qk, int len, int heads, int head_dim,
                           int rotary_dim, float theta)
{
    int pairs = rotary_dim/2;
    double invf[128];
    int d = heads*head_dim;
    int p, pos, h;
    for (p=0;p<pairs;p++) invf[p] = 1.0/pow(theta, (double)(2*p)/rotary_dim);
    for (pos=0; pos<len; pos++){
        for (h=0; h<heads; h++){
            float *v = qk + (size_t)pos*d + (size_t)h*head_dim;
            for (p=0;p<pairs;p++){
                double fr = pos*invf[p];
                float cr=cosf((float)fr), sr=sinf((float)fr);
                /* SPEC ref_pytorch._rotary: rotate (p, p+pairs) halves, not adjacent pairs.
                 * Adjacent-pair form made every pos>0 token diverge; token 0 matched
                 * only because its angle is zero. */
                int i0=p, i1=pairs+p;
                if (i1 >= head_dim) break;
                float a=v[i0], b=v[i1];
                v[i0]=a*cr - b*sr;
                v[i1]=b*cr + a*sr;
            }
        }
    }
}

/* ---- init ---- */

wubumm_flowmodel_t *wubumm_flowmodel_init(
    int in_channels, int cond, int d, int layers, int heads, int head_dim,
    int ff_inner, int rotary_dim, int max_len,
    const float *pre_conv, const float *proj_in,
    const float *time_w1, const float *time_b1,
    const float *time_w2, const float *time_b2, const float *time_proj,
    const float *proj_out, const float *post_conv,
    const float **blk, const float **norms, const float **fbias)
{
    wubumm_flowmodel_t *m = (wubumm_flowmodel_t*)calloc(1,sizeof(*m));
    if (!m) return NULL;
    m->in_channels=in_channels; m->cond=cond; m->d=d; m->layers=layers;
    m->heads=heads; m->head_dim=head_dim; m->ff_inner=ff_inner;
    m->rotary_dim=rotary_dim; m->max_len=max_len; m->bf16=0;
    m->pre_conv=pre_conv; m->proj_in=proj_in;
    m->time_w1=time_w1; m->time_b1=time_b1;
    m->time_w2=time_w2; m->time_b2=time_b2; m->time_proj=time_proj;
    m->proj_out=proj_out; m->post_conv=post_conv;
    m->w.f.blk=blk; m->w.f.norms=norms; m->w.f.fbias=fbias;
    m->x=(float*)malloc((size_t)(max_len+2)*d*sizeof(float));  /* +1 time token +1 headroom (block writes (t+1)*d) */
    m->q=(float*)calloc((size_t)(max_len+1)*heads*head_dim,sizeof(float));
    m->k=(float*)calloc((size_t)(max_len+1)*heads*head_dim,sizeof(float));
    m->v=(float*)calloc((size_t)(max_len+1)*heads*head_dim,sizeof(float));
    m->scores=(float*)malloc((size_t)heads*(max_len+1)*(max_len+1)*sizeof(float));
    m->ff_gate=(float*)malloc((size_t)ff_inner*sizeof(float));
    m->ff_up=(float*)malloc((size_t)ff_inner*sizeof(float));
    m->res=(float*)malloc((size_t)(max_len+2)*d*sizeof(float));
    if (!m->x||!m->q||!m->k||!m->v||!m->scores||!m->ff_gate||!m->ff_up||!m->res){
        wubumm_flowmodel_close(m); return NULL;
    }
    return m;
}

/* BF16 init: structural weights still F32; block weights as uint16. */
wubumm_flowmodel_t *wubumm_flowmodel_init_bf16(
    int in_channels, int cond, int d, int layers, int heads, int head_dim,
    int ff_inner, int rotary_dim, int max_len,
    const float *pre_conv, const float *proj_in,
    const float *time_w1, const float *time_b1,
    const float *time_w2, const float *time_b2, const float *time_proj,
    const float *proj_out, const float *post_conv,
    const uint16_t **blk, const uint16_t **norms, const uint16_t **fbias)
{
    wubumm_flowmodel_t *m = (wubumm_flowmodel_t*)calloc(1,sizeof(*m));
    if (!m) return NULL;
    m->in_channels=in_channels; m->cond=cond; m->d=d; m->layers=layers;
    m->heads=heads; m->head_dim=head_dim; m->ff_inner=ff_inner;
    m->rotary_dim=rotary_dim; m->max_len=max_len; m->bf16=1;
    m->pre_conv=pre_conv; m->proj_in=proj_in;
    m->time_w1=time_w1; m->time_b1=time_b1;
    m->time_w2=time_w2; m->time_b2=time_b2; m->time_proj=time_proj;
    m->proj_out=proj_out; m->post_conv=post_conv;
    m->w.b.blk=blk; m->w.b.norms=norms; m->w.b.fbias=fbias;
    m->x=(float*)malloc((size_t)(max_len+2)*d*sizeof(float));  /* +1 time token +1 headroom (block writes (t+1)*d) */
    m->q=(float*)calloc((size_t)(max_len+1)*heads*head_dim,sizeof(float));
    m->k=(float*)calloc((size_t)(max_len+1)*heads*head_dim,sizeof(float));
    m->v=(float*)calloc((size_t)(max_len+1)*heads*head_dim,sizeof(float));
    m->scores=(float*)malloc((size_t)heads*(max_len+1)*(max_len+1)*sizeof(float));
    m->ff_gate=(float*)malloc((size_t)ff_inner*sizeof(float));
    m->ff_up=(float*)malloc((size_t)ff_inner*sizeof(float));
    m->res=(float*)malloc((size_t)(max_len+2)*d*sizeof(float));
    if (!m->x||!m->q||!m->k||!m->v||!m->scores||!m->ff_gate||!m->ff_up||!m->res){
        wubumm_flowmodel_close(m); return NULL;
    }
    return m;
}

/* ---- forward ---- */

/* latent [in_channels, len] (column-major: latent[c*len + t]); condition [cond, len].
 * timestep in [0,1]. out [in_channels, len] written to `latent` in place. */
/* Forward pass — CPU implementation. GPU dispatch is in wubumm_flowmodel_gpu.c */
void wubumm_flowmodel_forward_cpu(wubumm_flowmodel_t *m, float *latent,
                                   const float *condition, float timestep)
{
    int L = m->max_len, ic=m->in_channels, cd=m->cond, d=m->d;
    int concat = 2*ic + cd;
    int c, t, c2, i;
    float *tmp = (float*)malloc((size_t)L*concat*sizeof(float));
    float *temb = (float*)malloc((size_t)d*sizeof(float));
    if (!tmp || !temb) { free(tmp); free(temb); return; }

    /* 1. cat([latent, zeros, condition], channels) */
    float *inp = (float*)malloc((size_t)concat*L*sizeof(float));
    if (!inp){ free(tmp); free(temb); return; }
    for (c=0;c<ic;c++) for (t=0;t<L;t++) inp[c*L+t]=latent[c*L+t];
    for (c=ic;c<2*ic;c++) for (t=0;t<L;t++) inp[c*L+t]=0.0f;
    for (c=0;c<cd;c++) for (t=0;t<L;t++) inp[(2*ic+c)*L+t]=condition[c*L+t];

    /* 2. preprocess_conv (1x1) + residual -> tmp [L, concat] */
    for (c=0;c<concat;c++) for (t=0;t<L;t++){
        double s=0;
        for (c2=0;c2<concat;c2++) s += (double)m->pre_conv[c*concat+c2]*(double)inp[c2*L+t];
        tmp[t*concat+c] = (float)s + inp[c*L+t];
    }
    free(inp);

    /* 4. time embedding: temb = time_w2·silu(time_w1·(time_proj·timestep) + b1) + b2 */
    {
        int fourier=256;
        float *angle = (float*)malloc((size_t)(fourier/2)*sizeof(float));
        float *emb = (float*)malloc((size_t)fourier*sizeof(float));
        float *mid = (float*)malloc((size_t)d*sizeof(float));
        for (i=0;i<fourier/2;i++) angle[i]=2.0f*(float)M_PI*timestep*m->time_proj[i];
        for (i=0;i<fourier/2;i++){ emb[i]=cosf(angle[i]); emb[fourier/2+i]=sinf(angle[i]); }
        for (i=0;i<d;i++){
            double s=0;
            for (c=0;c<fourier;c++) s+=(double)m->time_w1[i*fourier+c]*emb[c];
            mid[i]=(float)s+m->time_b1[i];
        }
        for (i=0;i<d;i++) mid[i]=wubumm_silu_folded(mid[i]);
        for (i=0;i<d;i++){
            double s=0;
            for (c=0;c<d;c++) s+=(double)m->time_w2[i*d+c]*mid[c];
            temb[i]=(float)s+m->time_b2[i];
        }
        free(angle);free(emb);free(mid);
    }

    /* 5. proj_in [concat->d] on [L,concat] -> x [L,d] */
    for (t=0;t<L;t++) for (i=0;i<d;i++){
        double s=0;
        for (c=0;c<concat;c++) s+=(double)m->proj_in[i*concat+c]*tmp[t*concat+c];
        m->x[t*d+i]=(float)s;
    }
    free(tmp);

    /* 6. prepend temb as token 0 -> len = L+1 */
    m->len = L+1;
    for (t=L-1; t>=0; t--) memcpy(m->x+(t+1)*d, m->x+t*d, (size_t)d*sizeof(float));
    memcpy(m->x, temb, (size_t)d*sizeof(float));
    free(temb);

    /* 7. transformer blocks */
    float scale = 1.0f/sqrtf((float)m->head_dim);
    int max_layer = m->layers;
    if (getenv("FLOW_LAYER_LIMIT")) max_layer = atoi(getenv("FLOW_LAYER_LIMIT"));
    double t_total = 0, t_gemm = 0, t_norm = 0, t_ffn = 0, t_attn = 0;
    for (int bl=0; bl<max_layer; bl++){
        double t0 = clock() / (double)CLOCKS_PER_SEC;
        const float **WF = m->w.f.blk + (size_t)bl*6;
        const uint16_t **WB = m->w.b.blk + (size_t)bl*6;
        const float **NF = m->w.f.norms + (size_t)bl*4;
        const uint16_t **NB = m->w.b.norms + (size_t)bl*4;
        const float **FF = m->w.f.fbias + (size_t)bl*2;
        const uint16_t **FB = m->w.b.fbias + (size_t)bl*2;

        /* F32 norm/bias copies for BF16 mode */
        float *n1w=(float*)malloc((size_t)d*sizeof(float));
        float *n1b=(float*)malloc((size_t)d*sizeof(float));
        float *n2w=(float*)malloc((size_t)d*sizeof(float));
        float *n2b=(float*)malloc((size_t)d*sizeof(float));
        float *fbi=(float*)malloc((size_t)2*m->ff_inner*sizeof(float));
        float *fbo=(float*)malloc((size_t)d*sizeof(float));
        const float *pn1w,*pn1b,*pn2w,*pn2b,*pfbi,*pfbo;
        if (m->bf16){
            wubumm_bf16_to_f32_row(NB[0],n1w,d); wubumm_bf16_to_f32_row(NB[1],n1b,d);
            wubumm_bf16_to_f32_row(NB[2],n2w,d); wubumm_bf16_to_f32_row(NB[3],n2b,d);
            wubumm_bf16_to_f32_row(FB[0],fbi,2*m->ff_inner); wubumm_bf16_to_f32_row(FB[1],fbo,d);
            pn1w=n1w;pn1b=n1b;pn2w=n2w;pn2b=n2b;pfbi=fbi;pfbo=fbo;
        } else { pn1w=NF[0];pn1b=NF[1];pn2w=NF[2];pn2b=NF[3];pfbi=FF[0];pfbo=FF[1]; }

        /* residual + attn(norm1(x)) */
        memcpy(m->res, m->x, (size_t)m->len*d*sizeof(float));
        for (t=0;t<m->len;t++) layernorm(m->x+t*d, pn1w, pn1b, d, 1e-5f);
        /* Q,K,V — batched GEMM (all tokens at once for efficiency) */
        double t_qkv = clock();
        if (m->bf16) {
            /* Q = x @ WQ^T: [len, d] x [d, hd] -> [len, hd] */
            wubumm_gemm_bf16(m->x, WB[0], m->q, m->len, d, d);
            wubumm_gemm_bf16(m->x, WB[1], m->k, m->len, d, d);
            wubumm_gemm_bf16(m->x, WB[2], m->v, m->len, d, d);
        } else {
            for (t=0;t<m->len;t++){
                wubumm_fused_qkv_f32(WF[0], WF[1], WF[2], m->x+t*d,
                                     m->q+t*d, m->k+t*d, m->v+t*d,
                                     m->heads*m->head_dim, d);
            }
        }
        t_qkv = (clock() - t_qkv) / (double)CLOCKS_PER_SEC;
        if (bl == 0) fprintf(stderr, "  QKV: %.3f s\n", t_qkv);
        partial_rotary(m->q, m->len, m->heads, m->head_dim, m->rotary_dim, 10000.0f);
        partial_rotary(m->k, m->len, m->heads, m->head_dim, m->rotary_dim, 10000.0f);
        memset(m->x, 0, (size_t)m->len*d*sizeof(float));
        seq_attention(m->q, m->k, m->v, m->scores, m->x, m->len, m->heads, m->head_dim, scale);
        /* to_out + residual — batched GEMM */
        float *ao=(float*)malloc((size_t)m->len*d*sizeof(float));
        if (m->bf16)
            wubumm_gemm_bf16(m->x, WB[3], ao, m->len, (long)m->heads*m->head_dim, d);
        else {
            for (t=0;t<m->len;t++)
                wubumm_gemv_f32(WF[3], m->x+t*d, ao+t*d, d, (long)m->heads*m->head_dim);
        }
        for (i=0;i<m->len*d;i++) m->x[i]=m->res[i]+ao[i];
        free(ao);

        /* residual + gated FFN(norm2(x)) — batched GEMM */
        memcpy(m->res, m->x, (size_t)m->len*d*sizeof(float));
        for (t=0;t<m->len;t++) layernorm(m->x+t*d, pn2w, pn2b, d, 1e-5f);
        double t_ffn_start = clock();
        if (m->bf16) {
            fprintf(stderr, "  FFN batched: len=%d ff=%d d=%d\n", m->len, m->ff_inner, d);
            /* gate = x @ W1^T: [len, d] x [ff, d] -> [len, ff] */
            /* Store in a contiguous buffer */
            float *gate_buf = (float*)malloc((size_t)m->len * m->ff_inner * sizeof(float));
            float *up_buf = (float*)malloc((size_t)m->len * m->ff_inner * sizeof(float));
            wubumm_gemm_bf16(m->x, WB[4], gate_buf, m->len, d, m->ff_inner);
            wubumm_gemm_bf16(m->x, WB[4]+(size_t)m->ff_inner*d, up_buf, m->len, d, m->ff_inner);
            /* SiLU(gate) * up + bias, then batched down projection */
            for (t=0;t<m->len;t++){
                for (i=0;i<m->ff_inner;i++){
                    float g = gate_buf[t*m->ff_inner+i] + pfbi[i];
                    float u = up_buf[t*m->ff_inner+i] + pfbi[m->ff_inner+i];
                    gate_buf[t*m->ff_inner+i] = g * wubumm_silu_folded(u);
                }
            }
            /* Batched down projection: [len, ff] x [ff, d] -> [len, d] */
            float *ffn_out = (float*)malloc((size_t)m->len * d * sizeof(float));
            wubumm_gemm_bf16(gate_buf, WB[5], ffn_out, m->len, m->ff_inner, d);
            /* Add bias + residual */
            for (t=0;t<m->len;t++){
                float *out = m->x + (size_t)t*d;
                for (i=0;i<d;i++) out[i] = ffn_out[t*d+i] + pfbo[i] + m->res[t*d+i];
            }
            free(ffn_out);
            free(gate_buf); free(up_buf);
        } else {
            for (t=0;t<m->len;t++){
                wubumm_gemv_f32(WF[4], m->x+t*d, m->ff_gate, m->ff_inner, d);
                wubumm_gemv_f32(WF[4]+(size_t)m->ff_inner*d, m->x+t*d, m->ff_up, m->ff_inner, d);
                for (i=0;i<m->ff_inner;i++){ m->ff_gate[i]+=pfbi[i]; m->ff_up[i]+=pfbi[m->ff_inner+i]; }
                for (i=0;i<m->ff_inner;i++) m->ff_gate[i] *= wubumm_silu_folded(m->ff_up[i]);
                float *out = m->x + (size_t)t*d;
                wubumm_gemv_f32(WF[5], m->ff_gate, out, d, m->ff_inner);
                for (i=0;i<d;i++) out[i] = out[i] + pfbo[i] + m->res[t*d+i];
            }
        }
        double t_ffn = (clock() - t_ffn_start) / (double)CLOCKS_PER_SEC;
        if (bl == 0) fprintf(stderr, "  FFN: %.3f s\n", t_ffn);
        /* x now contains ffn_out + bias + residual (correct) */
        /* (line 325 removed — it was discarding the FFN output!) */
        free(n1w);free(n1b);free(n2w);free(n2b);free(fbi);free(fbo);
        double t1 = clock() / (double)CLOCKS_PER_SEC;
        t_total += t1 - t0;
        if (bl == 0 || bl == 35)
            fprintf(stderr, "  layer %d: %.3f s\n", bl, t1 - t0);
    }
    fprintf(stderr, "  ALL LAYERS: %.2f s (%.3f s/layer)\n", t_total, t_total / m->layers);

    /* 8. drop time token -> proj_out [d->in_channels] */
    float *proj=(float*)malloc((size_t)L*m->in_channels*sizeof(float));
    for (t=0;t<L;t++) for (c=0;c<m->in_channels;c++){
        double s=0;
        for (i=0;i<d;i++) s+=(double)m->proj_out[c*d+i]*m->x[(t+1)*d+i];
        proj[t*m->in_channels+c]=(float)s;
    }
    /* 9. postprocess_conv (1x1) + residual -> latent [ic,L] */
    for (c=0;c<m->in_channels;c++) for (t=0;t<L;t++){
        double s=0;
        for (c2=0;c2<m->in_channels;c2++) s+=(double)m->post_conv[c*m->in_channels+c2]*proj[t*m->in_channels+c2];
        latent[c*L+t]=(float)s + proj[t*m->in_channels+c];
    }
    free(proj);
}

/* Exported for the GPU forward path to match CPU exactly. */
void wubumm_apply_partial_rotary(float *qk, int len, int heads, int head_dim,
                                 int rotary_dim, float theta) {
    partial_rotary(qk, len, heads, head_dim, rotary_dim, theta);
}

/* Forward declaration for CPU forward. */
void wubumm_flowmodel_forward_cpu(wubumm_flowmodel_t *m, float *latent,
                                   const float *condition, float timestep);

/* wubumm_flowmodel_forward: dispatches to CPU (GPU not compiled in).
 * Weak: when wubumm_flowmodel_gpu.c is linked, its strong definition of the
 * same name (real GPU dispatch) overrides this fallback. Standalone builds
 * (no GPU TU) keep using this. */
#ifndef WUBUMM_HAVE_GPU_FWD
__attribute__((weak)) void wubumm_flowmodel_forward(wubumm_flowmodel_t *m, float *latent,
                              const float *condition, float timestep) {
    wubumm_flowmodel_forward_cpu(m, latent, condition, timestep);
}
#endif

/* Destroy a flow transformer and free its workspaces. */
void wubumm_flowmodel_close(wubumm_flowmodel_t *m) {
    if (!m) return;
    free(m->x); free(m->q); free(m->k); free(m->v); free(m->scores);
    free(m->ff_gate); free(m->ff_up); free(m->res);
    free(m);
}
