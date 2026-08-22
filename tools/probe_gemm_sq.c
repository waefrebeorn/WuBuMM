/* probe_gemm_sq.c — does the GPU GEMM work for a SQUARE identity (no transpose ambiguity)? */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"
#include "wubumm_matmul.h"

#define N 4

int main(void){
    /* A = [1,2,3,4]; B = identity 4x4; C should = A if C=A@B */
    float A[N]; for(int i=0;i<N;i++)A[i]=(float)(i+1);
    float B[N*N]; for(int i=0;i<N*N;i++)B[i]=0; for(int i=0;i<N;i++)B[i*N+i]=1.0f;
    wubumm_gpu_t*g=wubumm_gpu_create(); if(!wubumm_gpu_available(g)){printf("no gpu\n");return 2;}
    wubumm_vk_ctx_t*v=wubumm_gpu_get_vk(g);
    wubumm_vk_buf_t*aren=wubumm_gpu_act_arena(g);
    wubumm_vk_buf_t*ad=wubumm_vk_arena_suballoc(v,aren,N*4,16); wubumm_vk_buf_upload(v,ad,A,N*4);
    wubumm_vk_buf_t*bd=wubumm_vk_arena_suballoc(v,aren,N*N*4,16); wubumm_vk_buf_upload(v,bd,B,N*N*4);
    wubumm_vk_buf_t*cd=wubumm_vk_arena_suballoc(v,aren,N*4,16);
    wubumm_gpu_gemm_dev(g,ad,bd,cd,1,N,N);
    float C[N]; wubumm_vk_buf_download(v,cd,C,N*4);
    printf("A = "); for(int i=0;i<N;i++)printf("%.2f ",A[i]);
    printf("\nC = "); for(int i=0;i<N;i++)printf("%.2f ",C[i]);
    printf("\n(expect C==A if C=A@B)\n");
    return 0;
}
