/* Test wubumm_rmsnorm in isolation vs a known input. */
#include <stdio.h>
#include <math.h>
#include "wubumm_rmsnorm.h"

int main(void){
    long d=16;
    float x[16], w[16];
    for(long i=0;i<d;i++){ x[i]=(float)(i+1)*0.1f; w[i]=0.5f; }
    /* expected: rms=sqrt(mean(x^2)); out_i = x_i/rms * w_i */
    float s=0; for(long i=0;i<d;i++) s+=x[i]*x[i];
    float rms=sqrtf(s/d+1e-6f);
    float exp[16]; for(long i=0;i<d;i++) exp[i]=x[i]/rms*w[i];
    wubumm_rmsnorm(x,w,d,1e-6f);
    float maxd=0; for(long i=0;i<d;i++){ float e=fabsf(x[i]-exp[i]); if(e>maxd)maxd=e; }
    printf("rms=%.5f maxdiff=%.6f\n", rms, maxd);
    for(long i=0;i<d;i++) printf("  x[%ld]=%.5f exp=%.5f\n", i, x[i], exp[i]);
    return 0;
}
