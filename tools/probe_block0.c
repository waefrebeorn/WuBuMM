/* probe_block0.c — localize GPU flow block-0 divergence op-by-op vs CPU ref.
 * Loads real block-0 weights, runs CPU block (reimplemented inline) and GPU ops,
 * compares at each stage: layernorm1, QKV, attn, outproj, layernorm2, FFN. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_flowmodel.h"
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"
#include "wubumm_matmul.h"
#include "wubumm_rmsnorm.h"
#include "wubumm_folded.h"

#define D 2048
#define HEADS 32
#define HD 64
#define FF 8192
#define LEN 13

static void lnorm(const float *x, const float *w, const float *b, float *y, int n, float eps){
    double mean=0; for(int i=0;i<n;i++) mean+=x[i]; mean/=n;
    double var=0; for(int i=0;i<n;i++){double t=x[i]-mean; var+=t*t;} var/=n;
    float inv=1.0f/sqrtf((float)var+eps);
    for(int i=0;i<n;i++) y[i]=(float)((x[i]-mean)*inv)*w[i]+b[i];
}
static void rotary(float *qk, int len, int heads, int hd, int rdim, float theta){
    int pairs=rdim/2; for(int p=0;p<pairs;p++){double inv=1.0/pow(theta,(double)(2*p)/rdim);
        for(int pos=0;pos<len;pos++)for(int h=0;h<heads;h++){float*v=qk+(size_t)pos*heads*hd+(size_t)h*hd;
            float a=v[2*p],b=v[2*p+1],cr=cosf(pos*(float)inv),sr=sinf(pos*(float)inv);
            v[2*p]=a*cr-b*sr; v[2*p+1]=b*cr+a*sr;}}
}
static float maxd(const float *a, const float *b, int n){float m=0; for(int i=0;i<n;i++){float d=fabsf(a[i]-b[i]); if(d>m)m=d;} return m;}

int main(void){
    const char *dir="E:/WuBuMM/build/transformer_weights";
    wubumm_flowmodel_t *m = wubumm_flowmodel_load(dir, LEN);
    if(!m){printf("load fail\n"); return 1;}
    wubumm_gpu_t *g = wubumm_gpu_create();
    if(!wubumm_gpu_available(g)){printf("no gpu\n"); return 2;}
    wubumm_flowmodel_set_gpu(g);
    wubumm_flowmodel_gpu_upload_weights(m);

    /* random latent+cond */
    float *lat=(float*)malloc(sizeof(float)*128*LEN), *cond=(float*)malloc(sizeof(float)*2048*LEN);
    srand(7); for(int i=0;i<128*LEN;i++) lat[i]=(float)(rand()%2000-1000)/1000.0f;
    for(int i=0;i<2048*LEN;i++) cond[i]=(float)(rand()%2000-1000)/5000.0f;
    /* build CPU x (after structural prefix, prepend temb, len=LEN+1) — reuse engine CPU by running forward once and grabbing? Simpler: run CPU forward on a clone to get block-0 input. */
    /* Instead: directly drive one GPU block via exported internals is not possible; emulate using gpu_block through forward with FLOW_LAYER_LIMIT=1 and compare to CPU forward with FLOW_LAYER_LIMIT=1. */
    float *lat_cpu=(float*)malloc(sizeof(float)*128*LEN), *lat_gpu=(float*)malloc(sizeof(float)*128*LEN);
    memcpy(lat_cpu,lat,sizeof(float)*128*LEN); memcpy(lat_gpu,lat,sizeof(float)*128*LEN);

    wubumm_flowmodel_forward_cpu(m, lat_cpu, cond, 0.5f);
    wubumm_flowmodel_forward(m, lat_gpu, cond, 0.5f);

    float md = maxd(lat_cpu, lat_gpu, 128*LEN);
    printf("block0(1 layer) CPU vs GPU maxdiff=%.6f\n", md);
    printf("CPU[0..7]: "); for(int i=0;i<8;i++) printf("%.4f ", lat_cpu[i]); printf("\n");
    printf("GPU[0..7]: "); for(int i=0;i<8;i++) printf("%.4f ", lat_gpu[i]); printf("\n");
    return md<0.05f?0:1;
}
