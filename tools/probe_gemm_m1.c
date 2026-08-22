/* probe_gemm_m1.c — does wubumm_gpu_gemm_dev handle M=1 correctly? */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"

#define M 1
#define N 4
#define K 3

static float maxd(const float*a,const float*b,int n){float m=0;for(int i=0;i<n;i++){float d=fabsf(a[i]-b[i]);if(d>m)m=d;}return m;}

int main(void){
    wubumm_gpu_t *g=wubumm_gpu_create(); if(!wubumm_gpu_available(g)){printf("no gpu\n");return 2;}
    struct wubumm_vk_ctx *vk=wubumm_gpu_get_vk(g);

    /* known A[M,K], B[K,N] */
    float A[M*K]={1,2,3};                      /* row0 = [1,2,3] */
    float B[K*N]={1,0,0,0, 0,1,0,0, 0,0,1,0}; /* B = I (K=N=3..4) -> B[0,0]=1,B[1,1]=1,B[2,2]=1 */
    /* CPU C = A@B : row0 = [1*1, 2*1, 3*1, 0] = [1,2,3,0] */
    float Cc[M*N]; for(int i=0;i<M*N;i++)Cc[i]=0;
    for(int r=0;r<M;r++)for(int c=0;c<N;c++){float s=0;for(int k=0;k<K;k++)s+=A[r*K+k]*B[k*N+c];Cc[r*N+c]=s;}

    wubumm_vk_buf_t *ab=wubumm_vk_arena_suballoc(vk,wubumm_gpu_act_arena(g),(size_t)M*K*4,16);
    wubumm_vk_buf_t *bb=wubumm_vk_arena_suballoc(vk,wubumm_gpu_act_arena(g),(size_t)K*N*4,16);
    wubumm_vk_buf_t *cb=wubumm_vk_arena_suballoc(vk,wubumm_gpu_act_arena(g),(size_t)M*N*4,16);
    wubumm_vk_buf_upload(vk,ab,A,(size_t)M*K*4);
    wubumm_vk_buf_upload(vk,bb,B,(size_t)K*N*4);
    wubumm_gpu_gemm_dev(g,ab,bb,cb,M,N,K);
    float Cg[M*N]; wubumm_vk_buf_download(vk,cb,Cg,(size_t)M*N*4);
    printf("[M=1] C=%.3f %.3f %.3f %.3f  cpu=%.3f %.3f %.3f %.3f  maxdiff=%.6f\n",
           Cg[0],Cg[1],Cg[2],Cg[3],Cc[0],Cc[1],Cc[2],Cc[3],maxd(Cc,Cg,M*N));

    /* now M=8 padded (7 zero rows) */
    #define M8 8
    float A8[M8*K]; for(int i=0;i<M8*K;i++)A8[i]=0; memcpy(A8,A,M*K*4);
    float Cc8[M8*N]; for(int i=0;i<M8*N;i++)Cc8[i]=0;
    for(int r=0;r<M8;r++)for(int c=0;c<N;c++){float s=0;for(int k=0;k<K;k++)s+=A8[r*K+k]*B[k*N+c];Cc8[r*N+c]=s;}
    wubumm_vk_buf_t *ab8=wubumm_vk_arena_suballoc(vk,wubumm_gpu_act_arena(g),(size_t)M8*K*4,16);
    wubumm_vk_buf_t *cb8=wubumm_vk_arena_suballoc(vk,wubumm_gpu_act_arena(g),(size_t)M8*N*4,16);
    wubumm_vk_buf_upload(vk,ab8,A8,(size_t)M8*K*4);
    wubumm_gpu_gemm_dev(g,ab8,bb,cb8,M8,N,K);
    float Cg8[M8*N]; wubumm_vk_buf_download(vk,cb8,Cg8,(size_t)M8*N*4);
    printf("[M=8] row0 C=%.3f %.3f %.3f %.3f  cpu=%.3f %.3f %.3f %.3f  maxdiff=%.6f\n",
           Cg8[0],Cg8[1],Cg8[2],Cg8[3],Cc8[0],Cc8[1],Cc8[2],Cc8[3],maxd(Cc8,Cg8,M8*N));
    return 0;
}
