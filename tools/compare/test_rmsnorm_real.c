/* Test wubumm_rmsnorm with REAL embedding + n1 data. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_rmsnorm.h"

static float *rd(const char *p, long n){ FILE *f=fopen(p,"rb"); if(!f){printf("no %s\n",p);exit(1);} float *b=malloc(n*4); fread(b,4,n,f); fclose(f); return b; }

int main(void){
    long d=4096;
    float *x=rd("build/c_embed_tok0.bin",d);
    float *w=rd("build/c_n1_L0.bin",d);
    /* correct */
    double s=0; for(long i=0;i<d;i++) s+=(double)x[i]*x[i];
    float rms=sqrtf((float)(s/d)+1e-6f);
    float *exp=malloc(d*4); for(long i=0;i<d;i++) exp[i]=x[i]/rms*w[i];
    /* C function */
    wubumm_rmsnorm(x,w,d,1e-6f);
    float maxd=0,sumd=0; for(long i=0;i<d;i++){ float e=fabsf(x[i]-exp[i]); if(e>maxd)maxd=e; sumd+=e; }
    float c_rms=0; for(long i=0;i<d;i++) c_rms+=x[i]*x[i]; c_rms=sqrtf(c_rms/d);
    printf("C ln1 rms=%.6f expected rms=%.6f maxdiff=%.6f sumdiff=%.4f\n", c_rms, sqrtf((float)(0)), maxd, sumd);
    printf("(expected rms should be ~rms(w)=0.00211)\n");
    printf("first5 C: "); for(int i=0;i<5;i++) printf("%.6f ",x[i]); printf("\n");
    printf("first5 exp:"); for(int i=0;i<5;i++) printf("%.6f ",exp[i]); printf("\n");
    return 0;
}
