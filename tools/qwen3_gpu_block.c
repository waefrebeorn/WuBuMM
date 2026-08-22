/* qwen3_gpu_block.c — CPU vs GPU Qwen3 block forward parity harness.
 * Loads the same synthetic block weights as qwen3_c_block.c, runs BOTH the
 * CPU forward (wubumm_qwen3_forward) and the GPU forward
 * (wubumm_qwen3_forward_gpu) for 2 positions, and cosine-compares.
 * Gate: cosine > 0.999 AND maxdiff < 1e-2 (GPU F32 GEMM is ~6e-5 scale). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_qwen3.h"
#include "wubumm_rmsnorm.h"
#include "wubumm_gpu.h"

#define H 16
#define QH 4
#define KVH 2
#define HD 8
#define FF 32
#define MAXCTX 8
#define BASE 10000.0f

static float *load(const char *name, long n) {
    char p[512]; snprintf(p, sizeof p, "build/qwen3ref/%s", name);
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "LOAD FAIL %s\n", p); exit(2); }
    float *b = (float*)malloc(n * sizeof(float));
    if (fread(b, sizeof(float), n, f) != (size_t)n) { fprintf(stderr, "READ FAIL %s\n", p); exit(2); }
    fclose(f);
    return b;
}
static float cosine(const float *a, const float *b, long n) {
    double d=0, na=0, nb=0;
    for (long i=0;i<n;i++){ d+=(double)a[i]*b[i]; na+=(double)a[i]*a[i]; nb+=(double)b[i]*b[i]; }
    return (float)(d / (sqrt(na)*sqrt(nb) + 1e-12));
}

int main(void) {
    float *wq = load("wq", (long)QH*HD*H);
    float *wk = load("wk", (long)KVH*HD*H);
    float *wv = load("wv", (long)KVH*HD*H);
    float *wo = load("wo", (long)H*QH*HD);
    float *w1 = load("w1", (long)FF*H);
    float *w3 = load("w3", (long)FF*H);
    float *w2 = load("w2", (long)H*FF);
    float *n1 = load("n1", H);
    float *n2 = load("n2", H);
    float *qn = load("qn", (long)QH*HD);
    float *kn = load("kn", (long)KVH*HD);
    float *x0 = load("x0", H);
    float *x1 = load("x1", H);

    float *kc = (float*)calloc((size_t)KVH*MAXCTX*HD, sizeof(float));
    float *vc = (float*)calloc((size_t)KVH*MAXCTX*HD, sizeof(float));

    wubumm_qwen3_t *b = wubumm_qwen3_init_ex(
        H, QH, KVH, HD, FF, MAXCTX,
        wq, wk, wv, wo, w1, w3, w2, n1, n2, qn, kn, BASE, kc, vc);
    if (!b) { fprintf(stderr, "init FAIL\n"); return 1; }

    /* CPU reference: run positions 0 then 1 (causal KV) */
    float xc0[H], xc1[H]; memcpy(xc0, x0, sizeof xc0); memcpy(xc1, x1, sizeof xc1);
    wubumm_qwen3_forward(b, xc0, 0);
    wubumm_qwen3_forward(b, xc1, 1);

    /* CPU Q replica for pos0 (to localize GPU divergence) */
    {
        float xn[H]; memcpy(xn, x0, sizeof xn);
        wubumm_rmsnorm(xn, n1, H, 1e-6f);
        float qc[(long)QH*HD];
        for (int o=0;o<QH*HD;o++){ double s=0; for(int i=0;i<H;i++) s+=(double)xn[i]*wq[i*(long)QH*HD+o]; qc[o]=(float)s; }
        fprintf(stderr, "CPUGEMV[:4]=%.4f %.4f %.4f %.4f\n", qc[0],qc[1],qc[2],qc[3]);
        /* CPU V replica for pos0 (to localize attn): v = x0 @ wv^T, then qk-norm, then rope */
        float vc[(long)KVH*HD];
        for (int o=0;o<KVH*HD;o++){ double s=0; for(int i=0;i<H;i++) s+=(double)xn[i]*wv[i*(long)KVH*HD+o]; vc[o]=(float)s; }
        for (int h=0;h<KVH;h++){ double ss=0; for(int i=0;i<HD;i++){int idx=h*HD+i; ss+=(double)vc[idx]*vc[idx];} ss=sqrt(ss+1e-6f); float gn=0; for(int i=0;i<HD;i++) gn+=(double)kn[h*HD+i]*kn[h*HD+i]; gn=sqrt(gn+1e-6f); for(int i=0;i<HD;i++){int idx=h*HD+i; vc[idx]=vc[idx]/ss*kn[idx];} }
        int half2=HD/2;
        for (int h=0;h<KVH;h++) for(int i=0;i<half2;i++){ int idx=h*HD+i; float freq=1.0f/powf(BASE,2.0f*i/HD); float a=(float)0*freq; float c=cosf(a),s=sinf(a); float x0v=vc[idx],x1v=vc[idx+half2]; vc[idx]=x0v*c-x1v*s; vc[idx+half2]=x0v*s+x1v*c; }
        fprintf(stderr, "CPUV[:4]=%.4f %.4f %.4f %.4f\n", vc[0],vc[1],vc[2],vc[3]);
        /* qk-norm */
        for (int h=0;h<QH;h++){ double ss=0; for(int i=0;i<HD;i++){int idx=h*HD+i; ss+=(double)qc[idx]*qc[idx];} ss=sqrt(ss+1e-6f); float gn=0; for(int i=0;i<HD;i++) gn+=(double)qn[h*HD+i]*qn[h*HD+i]; gn=sqrt(gn+1e-6f); for(int i=0;i<HD;i++){int idx=h*HD+i; qc[idx]=qc[idx]/ss*qn[idx];} }
        /* rope pos0 */
        int half=HD/2;
        for (int h=0;h<QH;h++) for(int i=0;i<half;i++){ int idx=h*HD+i; float freq=1.0f/powf(BASE,2.0f*i/HD); float a=(float)0*freq; float c=cosf(a),s=sinf(a); float x0v=qc[idx],x1v=qc[idx+half]; qc[idx]=x0v*c-x1v*s; qc[idx+half]=x0v*s+x1v*c; }
        fprintf(stderr, "CPUQ[:4]=%.4f %.4f %.4f %.4f\n", qc[0],qc[1],qc[2],qc[3]);
    }

    /* GPU: fresh block (separate KV state) */
    wubumm_qwen3_t *bg = wubumm_qwen3_init_ex(
        H, QH, KVH, HD, FF, MAXCTX,
        wq, wk, wv, wo, w1, w3, w2, n1, n2, qn, kn, BASE, kc, vc);
    wubumm_qwen3_gpu_enable();
    wubumm_qwen3_gpu_set_gpu(wubumm_gpu_create());
    float xg0[H], xg1[H]; memcpy(xg0, x0, sizeof xg0); memcpy(xg1, x1, sizeof xg1);
    wubumm_qwen3_forward_gpu(bg, xg0, 0);
    wubumm_qwen3_forward_gpu(bg, xg1, 1);

    float cos0 = cosine(xg0, xc0, H);
    float max0 = 0; for (int i=0;i<H;i++){ float e=fabsf(xg0[i]-xc0[i]); if (e>max0) max0=e; }
    float cos1 = cosine(xg1, xc1, H);
    float max1 = 0; for (int i=0;i<H;i++){ float e=fabsf(xg1[i]-xc1[i]); if (e>max1) max1=e; }

    printf("  Qwen3 GPU vs CPU pos0: cosine=%.6f maxdiff=%.6e\n", cos0, max0);
    printf("  Qwen3 GPU vs CPU pos1: cosine=%.6f maxdiff=%.6e\n", cos1, max1);
    int pass = (cos0 > 0.999f) && (cos1 > 0.999f) && (max0 < 1e-2f) && (max1 < 1e-2f);
    printf("  %s\n", pass ? "PASS (GPU parity)" : "FAIL");
    return pass ? 0 : 1;
}
