/* probe_elem.c — verify VK_SHADER_ELEMENTWISE_MUL (C = A * B). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"
#define N 8
int main(void){
    float A[N],B[N]; for(int i=0;i<N;i++){A[i]=(float)(i-3)*0.5f; B[i]=(float)(i+1)*0.3f;}
    wubumm_gpu_t*g=wubumm_gpu_create(); if(!wubumm_gpu_available(g)){printf("no gpu\n");return 2;}
    wubumm_vk_ctx_t*v=wubumm_gpu_get_vk(g); wubumm_vk_buf_t*aren=wubumm_gpu_act_arena(g);
    wubumm_vk_buf_t*ad=wubumm_vk_arena_suballoc(v,aren,N*4,16); wubumm_vk_buf_upload(v,ad,A,N*4);
    wubumm_vk_buf_t*bd=wubumm_vk_arena_suballoc(v,aren,N*4,16); wubumm_vk_buf_upload(v,bd,B,N*4);
    wubumm_vk_buf_t*cd=wubumm_vk_arena_suballoc(v,aren,N*4,16);
    wubumm_vk_dispatch(v, VK_SHADER_ELEMENTWISE_MUL, (wubumm_vk_buf_t*[]){ad,bd,cd}, 3,
                       (uint32_t[]){ (uint32_t)N, 0,0,0 }, 4, (uint32_t)((N+255)/256), 1, 1);
    float C[N]; wubumm_vk_buf_download(v,cd,C,N*4);
    printf("A*B ref = "); for(int i=0;i<N;i++)printf("%.3f ",A[i]*B[i]); printf("\ngpu     = "); for(int i=0;i<N;i++)printf("%.3f ",C[i]); printf("\n");
    return 0;
}
