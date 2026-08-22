/* probe_gemmdev.c — test wubumm_gpu_gemm_dev (arena path, used by flow block)
 * vs CPU wubumm_gemm_bf16 on REAL block-0 QKV weights. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_flowmodel.h"
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"
#include "wubumm_matmul.h"

#define D 2048
#define LEN 13
extern wubumm_flowmodel_t *wubumm_flowmodel_load(const char *d, int m);

static float maxd(const float*a,const float*b,int n){float m=0;for(int i=0;i<n;i++){float d=fabsf(a[i]-b[i]);if(d>m)m=d;}return m;}

int main(void){
    wubumm_flowmodel_t *m=wubumm_flowmodel_load("D:/WuBuMM_build/transformer_weights",LEN);
    if(!m){printf("load fail\n");return 1;}
    wubumm_gpu_t *g=wubumm_gpu_create(); if(!wubumm_gpu_available(g)){printf("no gpu\n");return 2;}
    wubumm_flowmodel_set_gpu(g); wubumm_flowmodel_gpu_upload_weights(m);
    struct wubumm_vk_ctx *vk=wubumm_gpu_get_vk(g);

    /* random x */
    srand(5); float *x=(float*)malloc(sizeof(float)*LEN*D);
    for(int i=0;i<LEN*D;i++) x[i]=(float)(rand()%2000-1000)/1000.0f;

    /* CPU ref QKV */
    const uint16_t **WB=m->w.b.blk;
    float *qc=(float*)calloc(LEN*D,4);
    wubumm_gemm_bf16(x, WB[0], qc, LEN, D, D);

    /* GPU dev GEMM: arena buffers like the real block */
    wubumm_vk_buf_t *xb=wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g), (size_t)LEN*D*4, 16);
    wubumm_vk_buf_t *wb=wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g), (size_t)D*D*4, 16);
    wubumm_vk_buf_t *yb=wubumm_vk_arena_suballoc(vk, wubumm_gpu_act_arena(g), (size_t)LEN*D*4, 16);
    /* upload x (host) and Wq(dequant F32) to arena slices via staging */
    float *wqf=(float*)malloc((size_t)D*D*4); wubumm_bf16_to_f32_row(WB[0],wqf,D*D);
    wubumm_vk_buf_upload(vk, xb, x, (size_t)LEN*D*4);
    wubumm_vk_buf_upload(vk, wb, wqf, (size_t)D*D*4);
    wubumm_gpu_gemm_dev(g, xb, wb, yb, LEN, D, D);
    float *qg=(float*)calloc(LEN*D,4);
    wubumm_vk_buf_download(vk, yb, qg, (size_t)LEN*D*4);
    printf("[GEMM DEV Q]  maxdiff=%.6f\n", maxd(qc,qg,LEN*D));

    /* also test standalone wubumm_gpu_gemm for comparison (takes float arrays) */
    float *qg3=(float*)calloc(LEN*D,4);
    wubumm_gpu_gemm(g, x, wqf, qg3, LEN, D, D);
    printf("[GEMM STD Q]  maxdiff=%.6f\n", maxd(qc,qg3,LEN*D));
    return 0;
}
