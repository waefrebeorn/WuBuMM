/*
 * bench_native.c — WuBuMM kernel benchmark: AVX2 vs scalar reference.
 * Proves our optimizations are actually faster (the whole point vs the
 * slow diffusers reference backend).
 *
 * Build: gcc -O2 -mavx2 -mfma -I src tools/bench_native.c $(SRC) -lm -o build/bench_native.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "wubumm_matmul.h"
#include "wubumm_gqa.h"
#include "wubumm_rmsnorm.h"
#include "wubumm_folded.h"

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec/1e9;
}

/* naive scalar gemv reference */
static void gemv_scalar(const float *W, const float *x, float *y, long M, long K) {
    for (long m=0;m<M;m++){ float s=0; const float*w=W+m*K; for(long k=0;k<K;k++) s+=w[k]*x[k]; y[m]=s; }
}

int main(void) {
    srand(1);
    /* GEMM-ish gemv benchmark: M=4096, K=4096 (a real Qwen3 FFN row count) */
    const long M=4096, K=4096;
    float *W=(float*)malloc(sizeof(float)*M*K);
    float *x=(float*)malloc(sizeof(float)*K);
    float *y1=(float*)malloc(sizeof(float)*M);
    float *y2=(float*)malloc(sizeof(float)*M);
    for (long i=0;i<M*K;i++) W[i]=(float)(rand()%100)/100.0f;
    for (long i=0;i<K;i++) x[i]=(float)(rand()%100)/100.0f;

    const int REP=50;
    /* warm + time AVX2 F32 */
    gemv_scalar(W,x,y1,M,K);
    double t0=now();
    for(int r=0;r<REP;r++) wubumm_gemv_f32(W,x,y2,M,K);
    double t_avx=(now()-t0)/REP;
    /* scalar reference timing (compiler -ffast-math may vectorize this) */
    t0=now();
    for(int r=0;r<REP;r++) gemv_scalar(W,x,y1,M,K);
    double t_sca=(now()-t0)/REP;

    /* BF16: convert weights once, time single + multithreaded */
    uint16_t *Wb=(uint16_t*)malloc(sizeof(uint16_t)*M*K);
    wubumm_f32_to_bf16(W, Wb, M*K);
    t0=now();
    for(int r=0;r<REP;r++) wubumm_gemv_bf16(Wb,x,y2,M,K);
    double t_bf16=(now()-t0)/REP;
    t0=now();
    for(int r=0;r<REP;r++) wubumm_gemv_bf16_mt(Wb,x,y2,M,K);
    double t_bf16mt=(now()-t0)/REP;

    /* maxdiff: compare the F32 AVX2 result (y2 from the F32 timing) to scalar.
     * NOTE: y2 is overwritten by the BF16 runs after this — capture F32 diff first. */
    wubumm_gemv_f32(W, x, y2, M, K);
    double maxdiff=0;
    for(long i=0;i<M;i++){ double d=fabs(y1[i]-y2[i]); if(d>maxdiff)maxdiff=d; }

    double mflops = (2.0*M*K/1e6) / t_avx;  /* FLOP / 1e6 = MFLOP, / seconds = MFLOP/s */
    printf("gemv 4096x4096 x4096\n");
    printf("  F32 AVX2:  %.2f ms/call  (%.0f MFLOP/s)\n", t_avx*1e3, mflops);
    printf("  scalar:    %.2f ms/call (GCC -ffast-math vectorizes the ref too)\n", t_sca*1e3);
    printf("  BF16 AVX2: %.2f ms/call  -> %.2fx vs F32\n", t_bf16*1e3, t_avx/t_bf16);
    printf("  BF16 +OMP: %.2f ms/call  -> %.2fx vs F32, %.2fx vs BF16\n",
           t_bf16mt*1e3, t_avx/t_bf16mt, t_bf16/t_bf16mt);
    printf("  maxdiff vs scalar: %.3e %s\n", maxdiff, maxdiff<1e-3?"OK":"MISMATCH");
    free(Wb);

    /* RMSNorm */
    float *rx=(float*)malloc(sizeof(float)*4096);
    float *rw=(float*)malloc(sizeof(float)*4096);
    for(int i=0;i<4096;i++){ rx[i]=(float)(rand()%100)/10.0f-5.0f; rw[i]=1.0f; }
    t0=now();
    for(int r=0;r<1000;r++) wubumm_rmsnorm(rx,rw,4096,1e-5f);
    double t_rms=(now()-t0)/1000;
    printf("\nrmsnorm 4096: %.3f us/call\n", t_rms*1e6);

    /* folded vs libm sin */
    t0=now();
    volatile float acc=0;
    for(int i=0;i<2000000;i++) acc+=wubumm_sin_folded((float)(i%628)/100.0f);
    double t_fold=(now()-t0)/2000000;
    t0=now();
    for(int i=0;i<2000000;i++) acc+=sinf((float)(i%628)/100.0f);
    double t_libm=(now()-t0)/2000000;
    printf("\nfolded sin: %.1f ns vs libm %.1f ns -> %.1fx (acc=%.2f)\n",
           t_fold*1e9, t_libm*1e9, t_libm/t_fold, (double)acc);

    free(W);free(x);free(y1);free(y2);free(rx);free(rw);
    return 0;
}
