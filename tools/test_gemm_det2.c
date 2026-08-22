/* test_gemm_det2.c — deterministic 2x2 GEMM, known values. */
#include <stdio.h>
#include "wubumm_gpu.h"
#include "wubumm_vk2.h"
int main(void){
    wubumm_gpu_t *g=wubumm_gpu_create(); if(!wubumm_gpu_available(g)){printf("NO GPU\n");return 2;}
    /* C[M,N]=A[M,K]·B[N,K]; M=N=K=2. A=[1,2,3,4]; B=[5,6,7,8] as [N,K]=[2,2]. */
    float A[4]={1,2,3,4};
    float B[4]={5,6,7,8};   /* B[0,0]=5 B[0,1]=6 B[1,0]=7 B[1,1]=8 */
    float C[4]={0,0,0,0};
    wubumm_gpu_gemm(g, A, B, C, 2, 2, 2);
    printf("GPU C = [%g, %g, %g, %g]\n", C[0],C[1],C[2],C[3]);
    printf("EXP C = [17, 23, 39, 53]   (C[r,n]=sum_k A[r,k]*B[n,k], B row-major [N,K])\n");
    return 0;
}
