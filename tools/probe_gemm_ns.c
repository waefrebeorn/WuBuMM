/* probe_gemm_ns.c — non-square N<K GEMM convention. A=[1,2,3,4] (K=4), B=[N=2,K=4] -> C should = A@B. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"
#include "wubumm_matmul.h"
#define K 4
#define N 2
int main(void){
    float A[K]; for(int i=0;i<K;i++)A[i]=(float)(i+1);   /* [1,2,3,4] */
    /* B as [N,K] row-major (N rows, K cols) */
    float B[N*K]; for(int i=0;i<N*K;i++)B[i]=(float)(i+1); /* row0=[1,2,3,4] row1=[5,6,7,8] */
    /* CPU reference: C[n] = sum_k A[k]*B[n,k] */
    float Cref[N]; for(int n=0;n<N;n++){double s=0; for(int k=0;k<K;k++)s+=(double)A[k]*B[n*K+k]; Cref[n]=(float)s;}
    wubumm_gpu_t*g=wubumm_gpu_create(); if(!wubumm_gpu_available(g)){printf("no gpu\n");return 2;}
    wubumm_vk_ctx_t*v=wubumm_gpu_get_vk(g);
    wubumm_vk_buf_t*aren=wubumm_gpu_act_arena(g);
    wubumm_vk_buf_t*ad=wubumm_vk_arena_suballoc(v,aren,K*4,16); wubumm_vk_buf_upload(v,ad,A,K*4);
    wubumm_vk_buf_t*bd=wubumm_vk_arena_suballoc(v,aren,N*K*4,16); wubumm_vk_buf_upload(v,bd,B,N*K*4);
    wubumm_vk_buf_t*cd=wubumm_vk_arena_suballoc(v,aren,N*4,16);
    wubumm_gpu_gemm_dev(g,ad,bd,cd,1,N,K);
    float C[N]; wubumm_vk_buf_download(v,cd,C,N*4);
    printf("Cref = "); for(int i=0;i<N;i++)printf("%.2f ",Cref[i]);
    printf("\nCgpu = "); for(int i=0;i<N;i++)printf("%.2f ",C[i]);
    printf("\n");
    return 0;
}
