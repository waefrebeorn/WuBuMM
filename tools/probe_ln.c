/* probe_ln.c — wubumm_gpu_layernorm vs CPU layernorm on REAL block-0 norm weights.
 * Uses malloc'd host buffers (not vk_buf->mapped) to avoid NULL-mapped artifacts. */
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

static void lnorm(const float*x,const float*w,const float*b,float*y,int n,float eps){
    double mean=0;for(int i=0;i<n;i++)mean+=x[i];mean/=n;double var=0;
    for(int i=0;i<n;i++){double t=x[i]-mean;var+=t*t;}var/=n;float inv=1/sqrtf((float)var+eps);
    for(int i=0;i<n;i++)y[i]=(float)((x[i]-mean)*inv)*w[i]+b[i];
}
static float maxd(const float*a,const float*b,int n){float m=0;for(int i=0;i<n;i++){float d=fabsf(a[i]-b[i]);if(d>m)m=d;}return m;}

int main(void){
    wubumm_flowmodel_t *m=wubumm_flowmodel_load("E:/WuBuMM/build/transformer_weights",LEN);
    if(!m){printf("load fail\n");return 1;}
    wubumm_gpu_t *g=wubumm_gpu_create(); if(!wubumm_gpu_available(g)){printf("no gpu\n");return 2;}
    wubumm_flowmodel_set_gpu(g); wubumm_flowmodel_gpu_upload_weights(m);

    srand(11); float *x=(float*)malloc(sizeof(float)*LEN*D);
    for(int i=0;i<LEN*D;i++) x[i]=(float)(rand()%2000-1000)/1000.0f;
    const uint16_t **NB=m->w.b.norms;
    float *n1w=(float*)malloc(D*4),*n1b=(float*)malloc(D*4);
    wubumm_bf16_to_f32_row(NB[0],n1w,D); wubumm_bf16_to_f32_row(NB[1],n1b,D);
    float *yc=(float*)malloc(sizeof(float)*LEN*D); lnorm(x,n1w,n1b,yc,LEN*D,1e-5f);
    /* deterministic x: x[r*D + c] = (float)(r*1000 + c) — reveals row/col stride bugs */
    for(int r=0;r<LEN;r++) for(int c=0;c<D;c++) x[r*D+c]=(float)(r*1000+c);

    float *yg=(float*)malloc(sizeof(float)*LEN*D);
    wubumm_gpu_layernorm(g,x,n1w,n1b,yg,LEN,D,1e-5f);
    /* row 0 vs row 1 at a few columns */
    printf("[STRIDE TEST] row0 Y[0,5]=%.4f Y[0,100]=%.4f\n", yg[5], yg[100]);
    printf("[STRIDE TEST] row1 Y[1,5]=%.4f Y[1,100]=%.4f  (should equal row0 if correct)\n", yg[1*D+5], yg[1*D+100]);
    printf("[STRIDE TEST] Y[1*D+5] vs Y[0*D+5]: %.4f vs %.4f\n", yg[1*D+5], yg[5]);
    free(yg);
    return 0;
}
