/* c_h3block_stagedump.c — stage-level debug for H3 block comparison.
 * Dumps each stage's output from both ref and engine for comparison.
 */
#include "wubumm_h3block.h"
#include "wubumm_matmul.h"
#include "wubumm_folded.h"
#include "wubumm_nf4.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static void fill_rand(float *buf, long n, unsigned seed) {
    for (long i = 0; i < n; i++) {
        seed = seed * 1103515245u + 12345u;
        buf[i] = ((float)(seed & 0x7fffffff) / (float)0x7fffffff) * 2.0f - 1.0f;
    }
}

/* Simplified reference that dumps stages */
static void h3block_ref_stages(
    const char *tag,
    const float *x, const float *temb, const int *adaln_indices,
    const float *rot_cos, const float *rot_sin,
    int seq_len, int hidden, int heads, int head_dim, int ffn_dim, int te_dim, int rotary_dim,
    const float *to_q, const float *to_k, const float *to_v, const float *to_out,
    const float *nq_w, const float *nk_w,
    const float *ff_w1, const float *ff_w2, const float *ff_wgate,
    const float *adaln_w, const float *adaln_b,
    const float *norm1_w, const float *norm2_w)
{
    int H = hidden, IH = heads * head_dim, FD = ffn_dim, MOD = 3;

    float *q_buf = malloc((size_t)seq_len * IH * sizeof(float));
    float *k_buf = malloc((size_t)seq_len * IH * sizeof(float));
    float *v_buf = malloc((size_t)seq_len * IH * sizeof(float));
    float *scores = malloc((size_t)heads * seq_len * seq_len * sizeof(float));
    float *attn_out = malloc((size_t)seq_len * IH * sizeof(float));
    float *norm1_out = malloc((size_t)seq_len * H * sizeof(float));
    float *norm2_out = malloc((size_t)seq_len * H * sizeof(float));
    float *adaln = malloc((size_t)(6 * MOD * H) * sizeof(float));
    float *silu_temb = malloc((size_t)te_dim * sizeof(float));
    float *ff_gate = malloc((size_t)FD * sizeof(float));
    float *ff_tmp = malloc((size_t)seq_len * FD * sizeof(float));
    float *res = malloc((size_t)seq_len * H * sizeof(float));
    float *x_out = malloc((size_t)seq_len * H * sizeof(float));

    /* AdaLN */
    for (int i = 0; i < te_dim; i++) {
        float s = 1.0f / (1.0f + expf(-temb[i]));
        silu_temb[i] = temb[i] * s;
    }
    int nparams = 6 * MOD * H;
    for (int i = 0; i < nparams; i++) {
        double acc = adaln_b ? (double)adaln_b[i] : 0.0;
        const float *wrow = adaln_w + (size_t)i * te_dim;
        for (int j = 0; j < te_dim; j++) acc += (double)wrow[j] * silu_temb[j];
        adaln[i] = (float)acc;
    }

    /* Stage 1: norm1 + AdaLN modulate */
    memcpy(res, x, (size_t)seq_len * H * sizeof(float));
    for (int s = 0; s < seq_len; s++) {
        int idx = adaln_indices[s];
        const float *smsa = adaln + (size_t)idx * 6 * H;
        const float *gmsa = adaln + (size_t)idx * 6 * H + 1*H;
        double ss = 0;
        for (int h = 0; h < H; h++) ss += (double)x[s*H+h] * x[s*H+h];
        float inv = (float)(1.0 / sqrt(ss / H + 1e-5));
        for (int h = 0; h < H; h++) {
            float val = x[s*H+h] * inv * norm1_w[h];
            norm1_out[s*H+h] = val * (1.0f + gmsa[h]) + smsa[h];
        }
    }
    /* dump stage 1 */
    {
        FILE *f = fopen("build/ref_stage1_norm1.bin", "wb");
        if (f) { fwrite(norm1_out, sizeof(float), (size_t)seq_len * H, f); fclose(f); }
        double rms = 0; for (long i = 0; i < (size_t)seq_len*H; i++) rms += (double)norm1_out[i]*norm1_out[i];
        fprintf(stderr, "REF stage1 (norm1+adaln): rms=%.4f\n", sqrtf((float)(rms/((size_t)seq_len*H))));
    }

    /* Q,K,V */
    for (int s = 0; s < seq_len; s++) {
        for (int o = 0; o < IH; o++) {
            double sq=0, sk=0, sv=0;
            const float *wq = to_q + (size_t)o*H, *wk = to_k + (size_t)o*H, *wv = to_v + (size_t)o*H;
            for (int i = 0; i < H; i++) {
                sq += (double)wq[i]*norm1_out[s*H+i];
                sk += (double)wk[i]*norm1_out[s*H+i];
                sv += (double)wv[i]*norm1_out[s*H+i];
            }
            q_buf[s*IH+o] = (float)sq; k_buf[s*IH+o] = (float)sk; v_buf[s*IH+o] = (float)sv;
        }
    }
    /* dump stage 2: Q */
    {
        FILE *f = fopen("build/ref_stage2_q.bin", "wb");
        if (f) { fwrite(q_buf, sizeof(float), (size_t)seq_len*IH, f); fclose(f); }
    }

    /* QK-norm + rotary */
    for (int s = 0; s < seq_len; s++) {
        for (int h = 0; h < heads; h++) {
            float *qh = q_buf + s*IH + h*head_dim;
            float *kh = k_buf + s*IH + h*head_dim;
            double sq=0, sk=0;
            for (int d=0; d<head_dim; d++) { sq+=(double)qh[d]*qh[d]; sk+=(double)kh[d]*kh[d]; }
            float iq = 1.0/sqrtf(sq/head_dim+1e-5), ik = 1.0/sqrtf(sk/head_dim+1e-5);
            for (int d=0; d<head_dim; d++) { qh[d]*=iq*nq_w[d]; kh[d]*=ik*nk_w[d]; }
            if (rot_cos && rot_sin && rotary_dim>0) {
                int rd = head_dim<rotary_dim?head_dim:rotary_dim;
                for (int d=0; d<rd/2; d++) {
                    float cr=rot_cos[s*rotary_dim+d], sn=rot_sin[s*rotary_dim+d];
                    float q0=qh[d], q1=qh[d+rd/2]; qh[d]=q0*cr-q1*sn; qh[d+rd/2]=q0*sn+q1*cr;
                    float k0=kh[d], k1=kh[d+rd/2]; kh[d]=k0*cr-k1*sn; kh[d+rd/2]=k0*sn+k1*cr;
                }
            }
        }
    }
    /* dump stage 3: Q after QK-norm+rotary */
    {
        FILE *f = fopen("build/ref_stage3_q_rot.bin", "wb");
        if (f) { fwrite(q_buf, sizeof(float), (size_t)seq_len*IH, f); fclose(f); }
    }

    /* Attention */
    {
        float scale = 1.0f/sqrtf((float)head_dim);
        for (int h=0; h<heads; h++) {
            float *Sh = scores + h*seq_len*seq_len;
            for (int i=0; i<seq_len; i++) {
                const float *qi = q_buf + i*IH + h*head_dim;
                for (int j=0; j<seq_len; j++) {
                    const float *kj = k_buf + j*IH + h*head_dim;
                    double dot=0; for (int d=0; d<head_dim; d++) dot+=(double)qi[d]*kj[d];
                    Sh[i*seq_len+j] = (float)dot*scale;
                }
            }
            for (int i=0; i<seq_len; i++) {
                float mx=-INFINITY; for (int j=0; j<seq_len; j++) { float s=Sh[i*seq_len+j]; if(s>mx)mx=s; }
                double sumexp=0; for (int j=0; j<seq_len; j++) sumexp+=expf(Sh[i*seq_len+j]-mx);
                float *oi = attn_out + i*IH + h*head_dim;
                memset(oi, 0, (size_t)head_dim*sizeof(float));
                for (int j=0; j<seq_len; j++) {
                    float a = (float)(expf(Sh[i*seq_len+j]-mx)/sumexp);
                    const float *vj = v_buf + j*IH + h*head_dim;
                    for (int d=0; d<head_dim; d++) oi[d]+=a*vj[d];
                }
            }
        }
    }
    /* dump stage 4: attn_out */
    {
        FILE *f = fopen("build/ref_stage4_attn.bin", "wb");
        if (f) { fwrite(attn_out, sizeof(float), (size_t)seq_len*IH, f); fclose(f); }
    }

    /* to_out + gate + residual */
    for (int s=0; s<seq_len; s++) {
        int idx = adaln_indices[s];
        const float *gate_msa = adaln + (size_t)idx*6*H + 2*H;
        for (int o=0; o<H; o++) {
            double acc=0; const float *wrow=to_out+(size_t)o*IH;
            for (int i=0; i<IH; i++) acc+=(double)wrow[i]*attn_out[s*IH+i];
            norm1_out[s*H+o] = (float)acc;
        }
        for (int h=0; h<H; h++) x_out[s*H+h] = res[s*H+h] + gate_msa[h]*norm1_out[s*H+h];
    }
    /* dump stage 5: after attn block */
    {
        FILE *f = fopen("build/ref_stage5_postattn.bin", "wb");
        if (f) { fwrite(x_out, sizeof(float), (size_t)seq_len*H, f); fclose(f); }
        double rms=0; for(long i=0;i<(size_t)seq_len*H;i++) rms+=(double)x_out[i]*x_out[i];
        fprintf(stderr, "REF stage5 (post-attn): rms=%.4f\n", sqrtf((float)(rms/((size_t)seq_len*H))));
    }

    /* FFN */
    memcpy(res, x_out, (size_t)seq_len*H*sizeof(float));
    for (int s=0; s<seq_len; s++) {
        int idx = adaln_indices[s];
        const float *smlp = adaln + (size_t)idx*6*H + 3*H;
        const float *gmlp = adaln + (size_t)idx*6*H + 4*H;
        double ss=0; for(int h=0; h<H; h++) ss+=(double)x_out[s*H+h]*x_out[s*H+h];
        float inv = 1.0/sqrtf(ss/H+1e-5);
        for (int h=0; h<H; h++) norm2_out[s*H+h] = x_out[s*H+h]*inv*norm2_w[h]*(1.0f+gmlp[h])+smlp[h];

        for (int o=0; o<FD; o++) {
            double acc=0; const float *wrow=ff_w1+(size_t)o*H;
            for (int i=0; i<H; i++) acc+=(double)wrow[i]*norm2_out[s*H+i];
            ff_tmp[s*FD+o] = (float)acc;
        }
        for (int o=0; o<FD; o++) {
            double acc=0; const float *wrow=ff_wgate+(size_t)o*H;
            for (int i=0; i<H; i++) acc+=(double)wrow[i]*norm2_out[s*H+i];
            ff_gate[o] = (float)acc;
        }
        for (int o=0; o<FD; o++) {
            float g=ff_gate[o], silu_g=g/(1.0f+expf(-g));
            ff_tmp[s*FD+o] *= silu_g;
        }
        for (int o=0; o<H; o++) {
            double acc=0; const float *wrow=ff_w2+(size_t)o*FD;
            for (int i=0; i<FD; i++) acc+=(double)wrow[i]*ff_tmp[s*FD+i];
            norm1_out[s*H+o] = (float)acc;
        }
        const float *gmlp_gate = adaln + (size_t)idx*6*H + 5*H;
        for (int h=0; h<H; h++) x_out[s*H+h] = res[s*H+h] + gmlp_gate[h]*norm1_out[s*H+h];
    }
    /* dump stage 6: final */
    {
        FILE *f = fopen("build/ref_stage6_final.bin", "wb");
        if (f) { fwrite(x_out, sizeof(float), (size_t)seq_len*H, f); fclose(f); }
        double rms=0; for(long i=0;i<(size_t)seq_len*H;i++) rms+=(double)x_out[i]*x_out[i];
        fprintf(stderr, "REF stage6 (final): rms=%.4f\n", sqrtf((float)(rms/((size_t)seq_len*H))));
    }

    free(q_buf); free(k_buf); free(v_buf); free(scores); free(attn_out);
    free(norm1_out); free(norm2_out); free(adaln); free(silu_temb);
    free(ff_gate); free(ff_tmp); free(res); free(x_out);
}

static void dump_buf(const char *name, const float *buf, long n) {
    FILE *f = fopen(name, "wb");
    if (f) { fwrite(buf, sizeof(float), n, f); fclose(f); }
    double rms=0; for(long i=0;i<n;i++) rms+=(double)buf[i]*buf[i];
    fprintf(stderr, "ENG %s: rms=%.4f file=build/%s.bin\n", name, sqrtf((float)(rms/n)), name);
}

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    const int H=5376, HEADS=56, HD=128, FD=14336, TE=2688, SEQ=4, MOD=3, ROT_DIM=96;
    unsigned seed=42;
    size_t n_ada=(size_t)6*MOD*H*TE;
    size_t n_toq=(size_t)HEADS*HD*H;

    float *to_q=malloc(n_toq*sizeof(float));
    float *to_k=malloc(n_toq*sizeof(float));
    float *to_v=malloc(n_toq*sizeof(float));
    float *to_out=malloc((size_t)H*HEADS*HD*sizeof(float));
    float *nq_w=malloc(HD*sizeof(float));
    float *nk_w=malloc(HD*sizeof(float));
    float *ff_w1=malloc((size_t)FD*H*sizeof(float));
    float *ff_w2=malloc((size_t)H*FD*sizeof(float));
    float *ff_wg=malloc((size_t)FD*H*sizeof(float));
    float *ada_w=malloc(n_ada*sizeof(float));
    float *ada_b=malloc((size_t)6*MOD*H*sizeof(float));
    float *n1w=malloc(H*sizeof(float));
    float *n2w=malloc(H*sizeof(float));
    fill_rand(to_q,n_toq,seed++); fill_rand(to_k,n_toq,seed++); fill_rand(to_v,n_toq,seed++);
    fill_rand(to_out,(size_t)H*HEADS*HD,seed++); fill_rand(nq_w,HD,seed++); fill_rand(nk_w,HD,seed++);
    fill_rand(ff_w1,(size_t)FD*H,seed++); fill_rand(ff_w2,(size_t)H*FD,seed++); fill_rand(ff_wg,(size_t)FD*H,seed++);
    fill_rand(ada_w,n_ada,seed++); fill_rand(ada_b,(size_t)6*MOD*H,seed++);
    fill_rand(n1w,H,seed++); fill_rand(n2w,H,seed++);

    float *x=malloc((size_t)SEQ*H*sizeof(float));
    float *temb=malloc(TE*sizeof(float));
    int *aidx=malloc(SEQ*sizeof(int));
    float *rc=malloc((size_t)SEQ*ROT_DIM*sizeof(float));
    float *rs=malloc((size_t)SEQ*ROT_DIM*sizeof(float));
    fill_rand(x,(size_t)SEQ*H,seed++); fill_rand(temb,TE,seed++);
    for(int i=0;i<SEQ;i++) aidx[i]=i%MOD;
    fill_rand(rc,(size_t)SEQ*ROT_DIM,seed++); fill_rand(rs,(size_t)SEQ*ROT_DIM,seed++);

    /* Reference */
    fprintf(stderr, "=== REFERENCE ===\n");
    h3block_ref_stages("ref", x, temb, aidx, rc, rs, SEQ, H, HEADS, HD, FD, TE, ROT_DIM,
        to_q, to_k, to_v, to_out, nq_w, nk_w, ff_w1, ff_w2, ff_wg, ada_w, ada_b, n1w, n2w);

    /* Engine */
    fprintf(stderr, "=== ENGINE ===\n");
    wubumm_h3block_t *blk = wubumm_h3block_init(H, HEADS, HD, FD, TE,
        to_q, to_k, to_v, to_out, nq_w, nk_w, ff_w1, ff_w2, ff_wg, ada_w, ada_b, n1w, n2w);
    float *eng_out = malloc((size_t)SEQ*H*sizeof(float));
    memcpy(eng_out, x, (size_t)SEQ*H*sizeof(float));
    size_t scratch_sz = (size_t)SEQ*HEADS*HD*3 + (size_t)HEADS*SEQ*SEQ + (size_t)SEQ*HEADS*HD;
    float *scratch = malloc(scratch_sz*sizeof(float));

    /* We need to instrument the engine to dump stages. The engine doesn't have built-in staging.
     * Instead, let's dump the engine output and compare stage-by-stage with the reference.
     * For now, just run the engine and dump final. */
    wubumm_h3block_forward(blk, eng_out, temb, aidx, rc, rs, SEQ, ROT_DIM, scratch);
    wubumm_h3block_close(blk);

    dump_buf("eng_final", eng_out, (size_t)SEQ*H);

    /* Compare stage 5 (post-attn) — but engine doesn't dump it. 
     * Let's just compare final outputs for now. */
    FILE *fr = fopen("build/ref_stage6_final.bin", "rb");
    FILE *fe = fopen("build/eng_final.bin", "rb");
    if (fr && fe) {
        float *ref_final = malloc((size_t)SEQ*H*sizeof(float));
        fread(ref_final, sizeof(float), (size_t)SEQ*H, fr); fclose(fr);
        float *eng_final = malloc((size_t)SEQ*H*sizeof(float));
        fread(eng_final, sizeof(float), (size_t)SEQ*H, fe); fclose(fe);

        double dot=0, na=0, nb=0;
        for(long i=0;i<(size_t)SEQ*H;i++){
            dot+=(double)ref_final[i]*(double)eng_final[i];
            na+=(double)ref_final[i]*(double)ref_final[i];
            nb+=(double)eng_final[i]*(double)eng_final[i];
        }
        double cos=dot/(sqrt(na)*sqrt(nb)+1e-12);
        float maxdiff=0;
        for(long i=0;i<(size_t)SEQ*H;i++){ float d=fabsf(ref_final[i]-eng_final[i]); if(d>maxdiff)maxdiff=d; }
        fprintf(stderr, "\nFINAL: cos=%.6f maxdiff=%.6e\n", cos, maxdiff);

        free(ref_final); free(eng_final);
    }

    free(to_q); free(to_k); free(to_v); free(to_out); free(nq_w); free(nk_w);
    free(ff_w1); free(ff_w2); free(ff_wg); free(ada_w); free(ada_b); free(n1w); free(n2w);
    free(x); free(temb); free(aidx); free(rc); free(rs); free(eng_out); free(scratch);
    return 0;
}
