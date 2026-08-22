/* probe_attn.c — test raw VK_SHADER_ATTENTION (arena path) vs CPU seq_attn on REAL
 * block-0 QKV (BF16 weights dequant -> F32, same as engine). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_flowmodel.h"
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"
#include "wubumm_matmul.h"
#include "wubumm_folded.h"

extern wubumm_flowmodel_t *wubumm_flowmodel_load(const char *weight_dir, int max_len);

#define D 2048
#define HEADS 32
#define HD 64
#define LEN 13
#define ROT 32

static void rotary(float*qk,int len,int heads,int hd,int rdim,float th){
    int pr=rdim/2;for(int p=0;p<pr;p++){double inv=1/pow(th,(double)(2*p)/rdim);
        for(int pos=0;pos<len;pos++)for(int h=0;h<heads;h++){float*v=qk+(size_t)pos*heads*hd+(size_t)h*hd;
            float a=v[2*p],b=v[2*p+1],cr=cosf(pos*(float)inv),sr=sinf(pos*(float)inv);
            v[2*p]=a*cr-b*sr;v[2*p+1]=b*cr+a*sr;}}
}
static void seqattn(const float*q,const float*k,const float*v,float*o,int len,int heads,int hd,float scale){
    int th=heads*hd;for(int h=0;h<heads;h++)for(int qi=0;qi<len;qi++){float sc[256],mx=-1e30f;
        for(int kk=0;kk<len;kk++){float dot=0;for(int d=0;d<hd;d++)dot+=q[qi*th+h*hd+d]*k[kk*th+h*hd+d];dot*=scale;sc[kk]=dot;if(dot>mx)mx=dot;}
        float su=0;for(int kk=0;kk<len;kk++){sc[kk]=expf(sc[kk]-mx);su+=sc[kk];}float inv=1/su;
        for(int d=0;d<hd;d++){float s=0;for(int kk=0;kk<len;kk++)s+=sc[kk]*inv*v[kk*th+h*hd+d];o[qi*th+h*hd+d]=s;}}
}
static float maxd(const float*a,const float*b,int n){float m=0;for(int i=0;i<n;i++){float d=fabsf(a[i]-b[i]);if(d>m)m=d;}return m;}

int main(void){
    wubumm_flowmodel_t *m=wubumm_flowmodel_load("D:/WuBuMM_build/transformer_weights",LEN);
    if(!m){printf("load fail\n");return 1;}
    wubumm_gpu_t *g=wubumm_gpu_create(); if(!wubumm_gpu_available(g)){printf("no gpu\n");return 2;}
    wubumm_flowmodel_set_gpu(g); wubumm_flowmodel_gpu_upload_weights(m);
    struct wubumm_vk_ctx *vk=wubumm_gpu_get_vk(g);

    srand(9); float *x=(float*)malloc(sizeof(float)*LEN*D);
    for(int i=0;i<LEN*D;i++) x[i]=(float)(rand()%2000-1000)/1000.0f;
    const uint16_t **WB=m->w.b.blk;
    float *q=(float*)malloc(sizeof(float)*LEN*D),*k=(float*)malloc(sizeof(float)*LEN*D),*v=(float*)malloc(sizeof(float)*LEN*D);
    wubumm_gemm_bf16(x,WB[0],q,LEN,D,D); wubumm_gemm_bf16(x,WB[1],k,LEN,D,D); wubumm_gemm_bf16(x,WB[2],v,LEN,D,D);
    rotary(q,LEN,HEADS,HD,ROT,10000.0f); rotary(k,LEN,HEADS,HD,ROT,10000.0f);
    float *oc=(float*)malloc(sizeof(float)*LEN*D); seqattn(q,k,v,oc,LEN,HEADS,HD,1.0f/sqrtf((float)HD));

    wubumm_vk_buf_t *qb=wubumm_vk_arena_suballoc(vk,wubumm_gpu_act_arena(g),(size_t)LEN*D*4,16);
    wubumm_vk_buf_t *kb=wubumm_vk_arena_suballoc(vk,wubumm_gpu_act_arena(g),(size_t)LEN*D*4,16);
    wubumm_vk_buf_t *vb=wubumm_vk_arena_suballoc(vk,wubumm_gpu_act_arena(g),(size_t)LEN*D*4,16);
    wubumm_vk_buf_t *ob=wubumm_vk_arena_suballoc(vk,wubumm_gpu_act_arena(g),(size_t)LEN*D*4,16);
    wubumm_vk_buf_upload(vk,qb,q,(size_t)LEN*D*4);wubumm_vk_buf_upload(vk,kb,k,(size_t)LEN*D*4);wubumm_vk_buf_upload(vk,vb,v,(size_t)LEN*D*4);
    union{float f;uint32_t u;}su;su.f=1.0f/sqrtf((float)HD);
    uint32_t push[]={(uint32_t)LEN,(uint32_t)HEADS,(uint32_t)HD,su.u};
    wubumm_vk_dispatch(vk,VK_SHADER_ATTENTION,(wubumm_vk_buf_t*[]){qb,kb,vb,ob},4,push,4,HEADS,LEN,1);
    float *og=(float*)malloc(sizeof(float)*LEN*D); wubumm_vk_buf_download(vk,ob,og,(size_t)LEN*D*4);
    float md=maxd(oc,og,LEN*D);
    printf("[ATTENTION arena]  maxdiff=%.6f  (CPU first: %.4f %.4f | GPU first: %.4f %.4f)\n",
           md, oc[0],oc[1], og[0],og[1]);
    return md<0.05f?0:1;
}
