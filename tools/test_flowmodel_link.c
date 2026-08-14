#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_flowmodel.h"

int main(void){
    printf("=== flowmodel forward test ===\n");
    const int IC=2,COND=4,D=8,LAYERS=1,HEADS=2,HD=4,FF=8,ROT=2,LEN=4,FOURIER=256;
    int concat=2*IC+COND;
    /* Use deterministic weights: small random via fixed seed */
    srand(42);
    float *pre=calloc(concat*concat,sizeof(float)),*pi=calloc(D*concat,sizeof(float));
    float *tw1=calloc(D*FOURIER,sizeof(float)),*tb1=calloc(D,sizeof(float));
    float *tw2=calloc(D*D,sizeof(float)),*tb2=calloc(D,sizeof(float));
    float *tp=calloc(FOURIER/2,sizeof(float)),*po=calloc(IC*D,sizeof(float)),*pc=calloc(IC*IC,sizeof(float));
    float *wq=calloc(D*D,sizeof(float)),*wk=calloc(D*D,sizeof(float)),*wv=calloc(D*D,sizeof(float));
    float *wo=calloc(D*D,sizeof(float)),*ffi=calloc(2*FF*D,sizeof(float)),*ffo=calloc(D*FF,sizeof(float));
    float *n1w=calloc(D,sizeof(float)),*n1b=calloc(D,sizeof(float)),*n2w=calloc(D,sizeof(float)),*n2b=calloc(D,sizeof(float));
    float *fbi=calloc(2*FF,sizeof(float)),*fbo=calloc(D,sizeof(float));
    int i,j;
    /* fill with small random values */
    for(j=0;j<concat*concat;j++) pre[j]=(float)(rand()%200-100)/1000.0f;
    for(j=0;j<D*concat;j++) pi[j]=(float)(rand()%200-100)/1000.0f;
    for(j=0;j<D*FOURIER;j++) tw1[j]=(float)(rand()%200-100)/1000.0f;
    for(j=0;j<D;j++) tb1[j]=(float)(rand()%200-100)/1000.0f;
    for(j=0;j<D*D;j++) tw2[j]=(float)(rand()%200-100)/1000.0f;
    for(j=0;j<D;j++) tb2[j]=(float)(rand()%200-100)/1000.0f;
    for(j=0;j<FOURIER/2;j++) tp[j]=(float)(rand()%200-100)/100.0f;
    for(j=0;j<IC*D;j++) po[j]=(float)(rand()%200-100)/1000.0f;
    for(j=0;j<IC*IC;j++) pc[j]=(float)(rand()%200-100)/1000.0f;
    for(j=0;j<D*D;j++){ wq[j]=(float)(rand()%200-100)/1000.0f; wk[j]=(float)(rand()%200-100)/1000.0f; wv[j]=(float)(rand()%200-100)/1000.0f; wo[j]=(float)(rand()%200-100)/1000.0f; }
    for(j=0;j<2*FF*D;j++) ffi[j]=(float)(rand()%200-100)/1000.0f;
    for(j=0;j<D*FF;j++) ffo[j]=(float)(rand()%200-100)/1000.0f;
    for(i=0;i<D;i++){ n1w[i]=1.0f; n1b[i]=0.0f; n2w[i]=1.0f; n2b[i]=0.0f; }
    for(j=0;j<2*FF;j++) fbi[j]=(float)(rand()%200-100)/1000.0f;
    for(j=0;j<D;j++) fbo[j]=(float)(rand()%200-100)/1000.0f;
    const float *blk[6]={wq,wk,wv,wo,ffi,ffo};
    const float *norms[4]={n1w,n1b,n2w,n2b};
    const float *fbias[2]={fbi,fbo};
    wubumm_flowmodel_t *m=wubumm_flowmodel_init(IC,COND,D,LAYERS,HEADS,HD,FF,ROT,LEN,
        pre,pi,tw1,tb1,tw2,tb2,tp,po,pc,blk,norms,fbias);
    if(!m){printf("FAIL init\n");return 1;}
    float latent[IC*LEN],cond[COND*LEN];
    for(i=0;i<IC*LEN;i++) latent[i]=(float)(rand()%200-100)/100.0f;
    for(i=0;i<COND*LEN;i++) cond[i]=(float)(rand()%200-100)/100.0f;
    wubumm_flowmodel_forward(m,latent,cond,0.5f);
    int finite=1,nz=0; double rms=0;
    for(i=0;i<IC*LEN;i++){ if(!isfinite(latent[i]))finite=0; if(latent[i]!=0)nz++; rms+=latent[i]*latent[i]; }
    rms=sqrt(rms/(IC*LEN));
    printf("out finite=%d nonzero=%d rms=%f\n",finite,nz,rms);
    wubumm_flowmodel_close(m);
    free(pre);free(pi);free(tw1);free(tb1);free(tw2);free(tb2);free(tp);free(po);free(pc);
    free(wq);free(wk);free(wv);free(wo);free(ffi);free(ffo);
    free(n1w);free(n1b);free(n2w);free(n2b);free(fbi);free(fbo);
    if(finite && nz>0 && rms>0 && rms<100){ printf("ALL PASSED\n"); return 0; }
    printf("FAILED\n"); return 1;
}
