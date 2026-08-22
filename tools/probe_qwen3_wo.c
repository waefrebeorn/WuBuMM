/* probe_qwen3_wo.c — isolate wo out-proj GEMM (non-transposed upload) vs CPU gemv. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_qwen3.h"
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"
#include "wubumm_matmul.h"

#define H 16
#define QHD 32

static float maxd(const float*a,const float*b,int n){float m=0;for(int i=0;i<n;i++){float d=fabsf(a[i]-b[i]);if(d>m)m=d;}return m;}
static float coss(const float*a,const float*b,int n){double d=0,na=0,nb=0;for(int i=0;i<n;i++){d+=(double)a[i]*b[i];na+=(double)a[i]*a[i];nb+=(double)b[i]*b[i];}return (float)(d/sqrt(na*nb));}

static void* load(const char*name,long n){
    char p[1024]; sprintf(p,"build/qwen3ref/%s",name);
    FILE*f=fopen(p,"rb"); if(!f){printf("load %s fail\n",name);exit(1);}
    float*b=malloc(n*4); if(fread(b,4,n,f)!=(size_t)n){printf("short %s\n",name);exit(1);} fclose(f); return b;
}

/* upload src[rows,cols] AS-IS (no transpose) */
static wubumm_vk_buf_t* up_w(wubumm_vk_ctx_t*v,const void*src,long rows,long cols,int bf16){
    long ne=rows*cols; float*tmp=malloc(ne*4); if(bf16)wubumm_bf16_to_f32_row((const uint16_t*)src,tmp,ne); else memcpy(tmp,src,ne*4);
    wubumm_vk_buf_t*b=wubumm_vk_buf_create(v,(size_t)ne*4,1); if(b)wubumm_vk_buf_upload(v,b,tmp,(size_t)ne*4); free(tmp); return b;
}

int main(void){
    float*wo=load("wo",(long)H*QHD);
    srand(7); float*attn=malloc(QHD*4); for(int i=0;i<QHD;i++)attn[i]=(float)(rand()%1000-500)/500.0f;
    float cpu[H]; wubumm_gemv_f32(wo,attn,cpu,H,QHD);  /* y[o]=sum_i wo[o*QHD+i]*attn[i] */

    wubumm_gpu_t*g=wubumm_gpu_create(); if(!wubumm_gpu_available(g)){printf("no gpu\n");return 2;}
    wubumm_vk_ctx_t*v=wubumm_gpu_get_vk(g);

    wubumm_vk_buf_t*ad=wubumm_vk_arena_suballoc(v,wubumm_gpu_act_arena(g),(size_t)QHD*4,16);
    wubumm_vk_buf_upload(v,ad,attn,(size_t)QHD*4);
    wubumm_vk_buf_t*cd=wubumm_vk_arena_suballoc(v,wubumm_gpu_act_arena(g),(size_t)H*4,16);

    /* B = wo as-is [N=H, K=QHD]; call gemm(1, H, QHD) -> C = attn @ wo^T */
    wubumm_vk_buf_t*bA=up_w(v,wo,H,QHD,0);
    wubumm_gpu_gemm_dev(g,ad,bA,cd,1,H,QHD);
    float gA[H]; wubumm_vk_buf_download(v,cd,gA,(size_t)H*4);
    printf("[A wo as-is, gemm(1,H,QHD)] cos=%.6f maxd=%.6f\n", coss(cpu,gA,H), maxd(cpu,gA,H));

    /* B = wo as-is but call with swapped N/K to see convention */
    wubumm_vk_buf_t*bB=up_w(v,wo,H,QHD,0);
    wubumm_gpu_gemm_dev(g,ad,bB,cd,1,QHD,H);
    float gB[H]; wubumm_vk_buf_download(v,cd,gB,(size_t)H*4);
    printf("[B wo as-is, gemm(1,QHD,H)] cos=%.6f maxd=%.6f\n", coss(cpu,gB,H), maxd(cpu,gB,H));
    return 0;
}
