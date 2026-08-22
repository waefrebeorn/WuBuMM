/* probe_qwen3_ffn.c — isolate w1/w3/w2 FFN GEMMs vs CPU gemv. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_qwen3.h"
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"
#include "wubumm_matmul.h"

#define H 16
#define FF 32
#define QHD 32

static float maxd(const float*a,const float*b,int n){float m=0;for(int i=0;i<n;i++){float d=fabsf(a[i]-b[i]);if(d>m)m=d;}return m;}
static float coss(const float*a,const float*b,int n){double d=0,na=0,nb=0;for(int i=0;i<n;i++){d+=(double)a[i]*b[i];na+=(double)a[i]*a[i];nb+=(double)b[i]*b[i];}return (float)(d/sqrt(na*nb));}
static void* load(const char*name,long n){char p[1024];sprintf(p,"build/qwen3ref/%s",name);FILE*f=fopen(p,"rb");if(!f){printf("load %s fail\n",name);exit(1);}float*b=malloc(n*4);if(fread(b,4,n,f)!=(size_t)n){printf("short\n");exit(1);}fclose(f);return b;}
static wubumm_vk_buf_t* up_w(wubumm_vk_ctx_t*v,const void*src,long rows,long cols,int bf16){long ne=rows*cols;float*tmp=malloc(ne*4);if(bf16)wubumm_bf16_to_f32_row((const uint16_t*)src,tmp,ne);else memcpy(tmp,src,ne*4);wubumm_vk_buf_t*b=wubumm_vk_buf_create(v,(size_t)ne*4,1);if(b)wubumm_vk_buf_upload(v,b,tmp,(size_t)ne*4);free(tmp);return b;}

int main(void){
    wubumm_gpu_t*g=wubumm_gpu_create(); if(!wubumm_gpu_available(g)){printf("no gpu\n");return 2;}
    wubumm_vk_ctx_t*v=wubumm_gpu_get_vk(g);
    wubumm_vk_buf_t*aren=wubumm_gpu_act_arena(g);
    srand(11);
    float*xt=NULL; long xN=0;
    /* test a GEMM: weight W loaded [rows,cols]; CPU uses gemv(W,x,y,M,K) y[o]=sum_i W[o*K+i]*x[i] */
    #define TEST(Wname,ROWS,COLS,M,K) do{ \
        float*W=load(Wname,(long)(ROWS)*(COLS)); \
        float*x=malloc((K)*4); for(int i=0;i<(K);i++)x[i]=(float)(rand()%1000-500)/500.0f; \
        float cpu[(M)]; wubumm_gemv_f32(W,x,cpu,(M),(K)); \
        wubumm_vk_buf_t*xd=wubumm_vk_arena_suballoc(v,aren,(size_t)(K)*4,16); wubumm_vk_buf_upload(v,xd,x,(size_t)(K)*4); \
        wubumm_vk_buf_t*cd=wubumm_vk_arena_suballoc(v,aren,(size_t)(M)*4,16); \
        wubumm_vk_buf_t*bd=up_w(v,W,(ROWS),(COLS),0); \
        wubumm_gpu_gemm_dev(g,xd,bd,cd,1,(M),(K)); \
        float gpu[(M)]; wubumm_vk_buf_download(v,cd,gpu,(size_t)(M)*4); \
        printf("[%s M=%d K=%d] cos=%.6f maxd=%.6f\n", Wname,(M),(K),coss(cpu,gpu,(M)),maxd(cpu,gpu,(M))); \
        free(W);free(x); \
    }while(0)

    TEST("w1", FF, H, FF, H);
    TEST("w3", FF, H, FF, H);
    TEST("w2", H, FF, H, FF);
    return 0;
}
