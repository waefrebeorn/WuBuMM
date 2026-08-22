/* probe_silu.c — verify VK_SHADER_SILU dispatch convention. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"

#define N 8
static float silu(float x){return x/(1.0f+expf(-x));}
int main(void){
    float A[N]; for(int i=0;i<N;i++)A[i]=(float)(i-4)*0.7f; /* -2.8..2.1 */
    float ref[N]; for(int i=0;i<N;i++)ref[i]=silu(A[i]);
    wubumm_gpu_t*g=wubumm_gpu_create(); if(!wubumm_gpu_available(g)){printf("no gpu\n");return 2;}
    wubumm_vk_ctx_t*v=wubumm_gpu_get_vk(g);
    wubumm_vk_buf_t*aren=wubumm_gpu_act_arena(g);
    wubumm_vk_buf_t*ad=wubumm_vk_arena_suballoc(v,aren,N*4,16); wubumm_vk_buf_upload(v,ad,A,N*4);
    wubumm_vk_buf_t*bd=wubumm_vk_arena_suballoc(v,aren,N*4,16);
    wubumm_vk_dispatch(v, VK_SHADER_SILU, (wubumm_vk_buf_t*[]){ad,bd}, 2,
                       (uint32_t[]){ (uint32_t)N, 0,0,0 }, 4, (uint32_t)((N+255)/256), 1, 1);
    float B[N]; wubumm_vk_buf_download(v,bd,B,N*4);
    printf("A  = "); for(int i=0;i<N;i++)printf("%.3f ",A[i]); printf("\n");
    printf("ref= "); for(int i=0;i<N;i++)printf("%.3f ",ref[i]); printf("\n");
    printf("gpu= "); for(int i=0;i<N;i++)printf("%.3f ",B[i]); printf("\n");
    return 0;
}
