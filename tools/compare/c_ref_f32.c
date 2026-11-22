/* c_ref_f32.c — independent F32 CPU reference of the Music3 flow transformer block.
 * Loads the SAME F32 .bin weights as the C11 engine. Runs N blocks in F32 (no BF16).
 * Writes final [len, D] block output to out_path as raw F32. Used as an
 * independent reference (separate code path from wubumm_flowmodel.c) for cosine
 * comparison against PyTorch and the GPU path.
 * Build: gcc -O2 -I src c_ref_f32.c -o c_ref_f32.exe (no engine deps; self-contained).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define D 2048
#define IC 128
#define COND 2048
#define LAYERS 36
#define HEADS 32
#define HD 64
#define FF 8192
#define ROT 32
#define FOURIER 256

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static float *load(const char *dir, const char *name, long n) {
    char p[2048]; snprintf(p,sizeof(p),"%s/%s",dir,name);
    FILE *f=fopen(p,"rb"); if(!f){fprintf(stderr,"FAIL open %s\n",p);exit(1);}
    float *b=malloc(n*sizeof(float));
    if(fread(b,4,n,f)!=(size_t)n){fprintf(stderr,"FAIL read %s\n",p);exit(1);}
    fclose(f); return b;
}
static void ln(const float*x,const float*w,const float*b,float*y,long n){
    double m=0; for(long i=0;i<n;i++)m+=x[i]; m/=n; double v=0;
    for(long i=0;i<n;i++){double t=x[i]-m; v+=t*t;} v/=n; float inv=1/sqrtf((float)v+1e-5f);
    for(long i=0;i<n;i++) y[i]=(x[i]-m)*inv*w[i]+b[i];
}
static void gemm(const float*A,const float*B,float*C,long M,long K,long N){
    /* C[M,N]=A[M,K]@B[N,K] (B row-major [N,K]) — matches PyTorch linear + GPU wrapper */
    for(long i=0;i<M;i++){ for(long j=0;j<N;j++){ double s=0;
        for(long k=0;k<K;k++) s+=(double)A[i*K+k]*(double)B[j*K+k];
        C[i*N+j]=(float)s; } }
}
static float silu(float x){ return x/(1.0f+expf(-x)); }

int main(int argc,char**argv){
    if(argc<4){fprintf(stderr,"usage: %s <weight_dir> <n_layers> <out_path> [latent_bin] [cond_bin]\n",argv[0]);return 1;}
    const char*wd=argv[1]; int nl=atoi(argv[2]); const char*outp=argv[3];
    const char*lf=argc>4?argv[4]:NULL;
    const char*cf=argc>5?argv[5]:NULL;
    long L = 12; long concat = 2*IC+COND; long len = L+1;

    /* structural */
    float *pre_conv=load(wd,"preprocess_conv.bin",concat*concat);
    float *proj_in=load(wd,"proj_in.bin",D*concat);
    float *time_proj=load(wd,"time_proj.bin",FOURIER/2);
    float *time_w1=load(wd,"time_w1.bin",D*FOURIER);
    float *time_b1=load(wd,"time_b1.bin",D);
    float *time_w2=load(wd,"time_w2.bin",D*D);
    float *time_b2=load(wd,"time_b2.bin",D);

    /* build a deterministic latent+condition (matches what the test uses) */
    float *latent=malloc(L*IC*sizeof(float)),*cond=malloc(L*COND*sizeof(float));
    if (lf && cf) {
        FILE *fl=fopen(lf,"rb"); FILE *fc=fopen(cf,"rb");
        if(fl && fc){ fread(latent,4,L*IC,fl); fread(cond,4,L*COND,fc); fclose(fl); fclose(fc); }
        else { fprintf(stderr,"WARN: input files missing, using srand(7)\n");
            srand(7);
            for(long i=0;i<L*IC;i++) latent[i]=((float)(rand()%2000-1000))/1000.0f;
            for(long i=0;i<L*COND;i++) cond[i]=((float)(rand()%2000-1000))/1000.0f; }
    } else {
        srand(7);
        for(long i=0;i<L*IC;i++) latent[i]=((float)(rand()%2000-1000))/1000.0f;
        for(long i=0;i<L*COND;i++) cond[i]=((float)(rand()%2000-1000))/1000.0f;
    }

    /* step1-3: cat, preprocess_conv + residual */
    float *inp=malloc(concat*L*sizeof(float));
    /* Python writes latent/cond as [L,IC] / [L,COND] row-major; the model wants
     * [channels, time] = latent.T / cond.T. The old c*L+t indexing transposed
     * them, so every latent row entered the block wrong (time token unaffected). */
    for(long c=0;c<IC;c++)for(long t=0;t<L;t++) inp[c*L+t]=latent[t*IC+c];
    for(long c=IC;c<2*IC;c++)for(long t=0;t<L;t++) inp[c*L+t]=0;
    for(long c=0;c<COND;c++)for(long t=0;t<L;t++) inp[(2*IC+c)*L+t]=cond[t*COND+c];
    float *tmp=malloc(len*D*sizeof(float)); /* we use [L,concat] then proj_in */
    float *tmpc=malloc(L*concat*sizeof(float));
    for(long c=0;c<concat;c++)for(long t=0;t<L;t++){ double s=0;
        for(long c2=0;c2<concat;c2++) s+=(double)pre_conv[c*concat+c2]*(double)inp[c2*L+t];
        tmpc[t*concat+c]=(float)s+inp[c*L+t]; }
    free(inp);

    /* time embed */
    float *temb=malloc(D*sizeof(float));
    float *angle=malloc((FOURIER/2)*sizeof(float));
    float *emb=malloc(FOURIER*sizeof(float));
    float *mid=malloc(D*sizeof(float));
    for(int i=0;i<FOURIER/2;i++) angle[i]=2.0f*(float)M_PI*0.5f*time_proj[i];
    for(int i=0;i<FOURIER/2;i++){emb[i]=cosf(angle[i]);emb[FOURIER/2+i]=sinf(angle[i]);}
    for(int i=0;i<D;i++){double s=0;for(int c=0;c<FOURIER;c++)s+=(double)time_w1[i*FOURIER+c]*emb[c];mid[i]=(float)s+time_b1[i];}
    for(int i=0;i<D;i++) mid[i]=silu(mid[i]);
    for(int i=0;i<D;i++){double s=0;for(int c=0;c<D;c++)s+=(double)time_w2[i*D+c]*mid[c];temb[i]=(float)s+time_b2[i];}

    /* proj_in [L,concat]->[L,D] */
    float *xh=malloc(len*D*sizeof(float));
    for(long t=0;t<L;t++)for(long i=0;i<D;i++){double s=0;
        for(long c=0;c<concat;c++) s+=(double)proj_in[i*concat+c]*tmpc[t*concat+c];
        xh[t*D+i]=(float)s;}
    free(tmpc);
    /* prepend temb as token 0 */
    memmove(xh+D, xh, L*D*sizeof(float));
    memcpy(xh, temb, D*sizeof(float));
    if (getenv("C_REF_DEBUG")) { FILE*f=fopen("build/cref_x0.bin","wb"); fwrite(xh,4,(size_t)len*D,f); fclose(f); }

    /* blocks */
    float *q=malloc(len*D*sizeof(float)),*k=malloc(len*D*sizeof(float)),*v=malloc(len*D*sizeof(float));
    float *attn=malloc(len*D*sizeof(float)),*ao=malloc(len*D*sizeof(float));
    float *xn=malloc(len*D*sizeof(float)),*xn2=malloc(len*D*sizeof(float));
    float *gate=malloc(len*FF*sizeof(float)),*up=malloc(len*FF*sizeof(float)),*ffo=malloc(len*D*sizeof(float));
    float *res=malloc(len*D*sizeof(float));
    for(int l=0;l<nl;l++){
        char p[64];
        snprintf(p,sizeof(p),"blk_%d_to_q.bin",l); float*Wq=load(wd,p,D*D);
        snprintf(p,sizeof(p),"blk_%d_to_k.bin",l); float*Wk=load(wd,p,D*D);
        snprintf(p,sizeof(p),"blk_%d_to_v.bin",l); float*Wv=load(wd,p,D*D);
        snprintf(p,sizeof(p),"blk_%d_to_out_0.bin",l); float*Wo=load(wd,p,D*D);
        snprintf(p,sizeof(p),"blk_%d_ff_in_w.bin",l); float*Fw=load(wd,p,2LL*FF*D);
        snprintf(p,sizeof(p),"blk_%d_ff_out_w.bin",l); float*Fo=load(wd,p,D*FF);
        snprintf(p,sizeof(p),"blk_%d_norm1_w.bin",l); float*N1w=load(wd,p,D);
        snprintf(p,sizeof(p),"blk_%d_norm1_b.bin",l); float*N1b=load(wd,p,D);
        snprintf(p,sizeof(p),"blk_%d_norm2_w.bin",l); float*N2w=load(wd,p,D);
        snprintf(p,sizeof(p),"blk_%d_norm2_b.bin",l); float*N2b=load(wd,p,D);
        snprintf(p,sizeof(p),"blk_%d_ff_in_b.bin",l); float*Fb=load(wd,p,2*FF);
        snprintf(p,sizeof(p),"blk_%d_ff_out_b.bin",l); float*Fob=load(wd,p,D);

        /* residual */
        memcpy(res, xh, len*D*sizeof(float));
        /* ln1 */
        for(long t=0;t<len;t++) ln(xh+t*D, N1w, N1b, xn+t*D, D);
        if (getenv("C_REF_DEBUG") && l==0) {
            FILE*f=fopen("build/cref_ln1_0.bin","wb"); fwrite(xn,4,(size_t)len*D,f); fclose(f);
        }
        /* QKV */
        gemm(xn, Wq, q, len, D, D);
        gemm(xn, Wk, k, len, D, D);
        gemm(xn, Wv, v, len, D, D);
        /* rotary on Q,K first ROT dims (partial rotary) */
        for(long t=0;t<len;t++){ for(int h=0;h<HEADS;h++){
            for(int d=0;d<ROT;d++){ int half=ROT/2; float *qq=q+t*D+h*HD, *kk=k+t*D+h*HD;
                if(d<half){ float ang=(float)t/ (float)powf(10000.0f,(float)(2*d)/ROT);
                    float ca=cosf(ang),sa=sinf(ang);
                    float a=qq[d],b=qq[half+d]; qq[d]=a*ca-b*sa; qq[half+d]=b*ca+a*sa;
                    float ka=kk[d],kb=kk[half+d]; kk[d]=ka*ca-kb*sa; kk[half+d]=kb*ca+ka*sa; }
            } } }
        /* attention per head */
        for(int h=0;h<HEADS;h++){ float scale=1.0f/sqrtf((float)HD);
            for(long t=0;t<len;t++){ double mx=-1e30; float sc[512];
                for(long s=0;s<len;s++){ double dot=0; float*qq=q+t*D+h*HD,*kk=k+s*D+h*HD;
                    for(int d=0;d<HD;d++) dot+=(double)qq[d]*(double)kk[d]; sc[s]=(float)(dot*scale); if(sc[s]>mx)mx=sc[s]; }
                double sum=0; for(long s=0;s<len;s++){ sc[s]=expf(sc[s]-mx); sum+=sc[s]; }
                float invs=(float)(1.0/sum);
                for(int d=0;d<HD;d++){ double acc=0; for(long s=0;s<len;s++){ float*vv=v+s*D+h*HD; acc+=(double)sc[s]*(double)vv[d]; }
                    attn[t*D+h*HD+d]=(float)(acc*invs); } } }
        /* out proj */
        if (getenv("C_REF_DEBUG") && l==0) {
            FILE*f=fopen("build/cref_attn_0.bin","wb"); fwrite(attn,4,(size_t)len*D,f); fclose(f);
        }
        gemm(attn, Wo, ao, len, D, D);
        for(long i=0;i<len*D;i++) xh[i]=res[i]+ao[i];
        /* ln2 + residual */
        memcpy(res, xh, len*D*sizeof(float));
        for(long t=0;t<len;t++) ln(xh+t*D, N2w, N2b, xn2+t*D, D);
        /* ff: gate=relu? no, silu; gate = silu(xn2@Wgate + bias1); up = xn2@Wup + bias2; out=gate*up@Wdown+bias */
        gemm(xn2, Fw, gate, len, D, 2*FF); /* [len,2*FF] */
        gemm(xn2, Fw+FF*D, up, len, D, FF); /* up = xn2 @ Wup where Wup = Fw[FF:,:] */
        for(long t=0;t<len;t++){ for(long i=0;i<FF;i++){
            float g = gate[t*2*FF+i] + Fb[i];
            float u = up[t*FF+i]      + Fb[FF+i];
            gate[t*2*FF+i] = g * silu(u); } }
        /* downproj: gate[?,FF] @ Fo[FF,D] -> ffo[?,D] */
        gemm(gate, Fo, ffo, len, FF, D);
        for(long i=0;i<len*D;i++) xh[i]=res[i]+ffo[i]+Fob[i%D]; /* + residual + out-bias */
        free(Wq);free(Wk);free(Wv);free(Wo);free(Fw);free(Fo);free(N1w);free(N1b);free(N2w);free(N2b);free(Fb);free(Fob);
    }
    FILE*f=fopen(outp,"wb"); fwrite(xh,4,len*D,f); fclose(f);
    printf("C_REF_F32 done: layers=%d len=%ld D=%d -> %s\n", nl, len, D, outp);
    return 0;
}
