// test_attention.c — GPU attention shader vs CPU reference.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"
static void cpu_attn(const float *Q,const float *K,const float *V,float *O,int len,int heads,int hd,float scale){
    int th=heads*hd;
    for(int h=0;h<heads;h++) for(int q=0;q<len;q++){
        float sc[4096]; float mx=-1e30f;
        for(int k=0;k<len;k++){ float d=0; for(int i=0;i<hd;i++) d+=Q[q*th+h*hd+i]*K[k*th+h*hd+i]; d*=scale; sc[k]=d; if(d>mx)mx=d; }
        float su=0; for(int k=0;k<len;k++){ sc[k]=expf(sc[k]-mx); su+=sc[k]; }
        for(int i=0;i<hd;i++){ float s=0; for(int k=0;k<len;k++) s+=sc[k]/su*V[k*th+h*hd+i]; O[q*th+h*hd+i]=s; }
    }
}
int main(int argc,char**argv){
    int len=atoi(argv[1]?argv[1]:"17"), heads=atoi(argv[2]?argv[2]:"32"), hd=atoi(argv[3]?argv[3]:"64");
    float scale=1.0f/sqrtf((float)hd);
    wubumm_gpu_t *g=wubumm_gpu_create(); if(!wubumm_gpu_available(g)){printf("NO GPU\n");return 2;}
    int th=heads*hd, n=len*th;
    float *Q=malloc(n*4),*K=malloc(n*4),*V=malloc(n*4),*O=malloc(n*4),*Oc=malloc(n*4);
    srand(1); for(int i=0;i<n;i++){Q[i]=(float)rand()/RAND_MAX;K[i]=(float)rand()/RAND_MAX;V[i]=(float)rand()/RAND_MAX;}
    wubumm_vk_buf_t *qb=wubumm_vk_buf_create(wubumm_gpu_get_vk(g),n*4,1);
    wubumm_vk_buf_t *kb=wubumm_vk_buf_create(wubumm_gpu_get_vk(g),n*4,1);
    wubumm_vk_buf_t *vb=wubumm_vk_buf_create(wubumm_gpu_get_vk(g),n*4,1);
    wubumm_vk_buf_t *ob=wubumm_vk_buf_create(wubumm_gpu_get_vk(g),n*4,1);
    wubumm_vk_buf_upload(wubumm_gpu_get_vk(g),qb,Q,n*4);
    wubumm_vk_buf_upload(wubumm_gpu_get_vk(g),kb,K,n*4);
    wubumm_vk_buf_upload(wubumm_gpu_get_vk(g),vb,V,n*4);
    union{float f;uint32_t u;} su; su.f=scale;
    uint32_t push[]={(uint32_t)len,(uint32_t)heads,(uint32_t)hd,su.u};
    wubumm_vk_buf_t *bs[]={qb,kb,vb,ob};
    wubumm_vk_dispatch(wubumm_gpu_get_vk(g), VK_SHADER_ATTENTION, bs, 4, push, 4, heads, len, 1);
    wubumm_vk_buf_download(wubumm_gpu_get_vk(g),ob,O,n*4);
    cpu_attn(Q,K,V,Oc,len,heads,hd,scale);
    float md=0; for(int i=0;i<n;i++){float d=fabsf(O[i]-Oc[i]); if(d>md)md=d;}
    printf("ATTN len=%d heads=%d hd=%d scale=%.4f: maxdiff=%.6f\n", len,heads,hd,scale,md);
    printf("  GPU O[0..4]=%.4f %.4f %.4f %.4f\n", O[0],O[1],O[2],O[3]);
    printf("  CPU O[0..4]=%.4f %.4f %.4f %.4f\n", Oc[0],Oc[1],Oc[2],Oc[3]);
    return 0;
}
