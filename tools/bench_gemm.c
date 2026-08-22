/* bench_gemm.c — timing of wubumm_gpu_gemm vs naive CPU at FFN scale. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"
int main(int argc, char**argv){
    int M=atoi(argv[1]?argv[1]:"17"), N=atoi(argv[2]?argv[2]:"8192"), K=atoi(argv[3]?argv[3]:"2048");
    wubumm_gpu_t *g=wubumm_gpu_create(); if(!wubumm_gpu_available(g)){printf("NO GPU\n");return 2;}
    size_t sa=(size_t)M*K, sb=(size_t)N*K, sc=(size_t)M*N;
    float *A=malloc(sa*4),*B=malloc(sb*4),*C=malloc(sc*4),*Cc=malloc(sc*4);
    srand(1); for(size_t i=0;i<sa;i++)A[i]=(float)rand()/RAND_MAX; for(size_t i=0;i<sb;i++)B[i]=(float)rand()/RAND_MAX;
    int iters=20;
    wubumm_vk_buf_t *arena = wubumm_gpu_act_arena(g);
    clock_t t0=clock(); for(int i=0;i<iters;i++){ wubumm_vk_arena_reset(arena); wubumm_gpu_gemm(g,A,B,C,M,N,K); } double gt=(double)(clock()-t0)/CLOCKS_PER_SEC/iters;
    t0=clock(); for(int i=0;i<iters;i++){ for(int m=0;m<M;m++) for(int n=0;n<N;n++){ double s=0; for(int k=0;k<K;k++) s+=(double)A[m*K+k]*(double)B[n*K+k]; Cc[m*N+n]=(float)s; } } double ct=(double)(clock()-t0)/CLOCKS_PER_SEC/iters;
    printf("GEMM %dx%d x %dx%d: GPU=%.4fs CPU=%.4fs speedup=%.2fx\n", M,K,N,K, gt, ct, ct/(gt>1e-9?gt:1e-9));
    for(int i=0;i<(M<N?M*N:8);i+=1){ if(i%8==0) printf("  [%d]: GPU=", i); printf("%.3f ", C[i]); }
    printf("\n  [%d]: CPU=", 0); for(int i=0;i<8;i++) printf("%.3f ", Cc[i]); printf("\n");
    /* verify */
    float md=0; for(size_t i=0;i<sc;i++){ float d=fabsf(C[i]-Cc[i]); if(d>md)md=d; }
    printf("  maxdiff GPU vs CPU=%.6f\n", md);
    return 0;
}
