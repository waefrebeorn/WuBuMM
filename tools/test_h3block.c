/* test_h3block.c — verify H3 transformer block forward */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "wubumm_h3block.h"

int main(void){
    printf("=== H3 transformer block test ===\n");
    /* Small geometry: H=16, heads=2, hd=8 (inner=16), ffn=32, te=16 */
    const int H=16, NH=2, HD=8, IH=16, FD=32, TE=16, SL=4, RD=8;
    /* Allocate weights */
    float *to_q=calloc(IH*H,sizeof(float)),*to_k=calloc(IH*H,sizeof(float));
    float *to_v=calloc(IH*H,sizeof(float)),*to_out=calloc(H*IH,sizeof(float));
    float *nq_w=calloc(HD,sizeof(float)),*nk_w=calloc(HD,sizeof(float));
    float *ff1=calloc(FD*H,sizeof(float)),*ff2=calloc(H*FD,sizeof(float)),*ffg=calloc(FD*H,sizeof(float));
    float *adaln_w=calloc(6*3*H*TE,sizeof(float)),*adaln_b=calloc(6*3*H,sizeof(float));
    float *norm1_w=calloc(H,sizeof(float)),*norm2_w=calloc(H,sizeof(float));
    int i;
    /* Identity-ish weights */
    for (i=0;i<IH*H;i++){ to_q[i]=(float)(rand()%200-100)/1000.0f; to_k[i]=(float)(rand()%200-100)/1000.0f; to_v[i]=(float)(rand()%200-100)/1000.0f; }
    for (i=0;i<H*IH;i++) to_out[i]=(float)(rand()%200-100)/1000.0f;
    for (i=0;i<HD;i++){ nq_w[i]=1.0f; nk_w[i]=1.0f; }
    for (i=0;i<FD*H;i++){ ff1[i]=(float)(rand()%200-100)/1000.0f; ffg[i]=(float)(rand()%200-100)/1000.0f; }
    for (i=0;i<H*FD;i++) ff2[i]=(float)(rand()%200-100)/1000.0f;
    for (i=0;i<6*3*H*TE;i++) adaln_w[i]=(float)(rand()%200-100)/10000.0f;
    for (i=0;i<6*3*H;i++) adaln_b[i]=0.0f;
    for (i=0;i<H;i++){ norm1_w[i]=1.0f; norm2_w[i]=1.0f; }
    wubumm_h3block_t *b = wubumm_h3block_init(H,NH,HD,FD,TE,
        to_q,to_k,to_v,to_out, nq_w,nk_w, ff1,ff2,ffg, adaln_w,adaln_b, norm1_w,norm2_w);
    if (!b){ printf("FAIL init\n"); return 1; }
    /* Input */
    float *x = malloc((size_t)SL*H*sizeof(float));
    for (i=0;i<SL*H;i++) x[i]=(float)(rand()%200-100)/100.0f;
    float temb[TE];
    for (i=0;i<TE;i++) temb[i]=(float)(rand()%200-100)/100.0f;
    int adaln_idx[SL];
    for (i=0;i<SL;i++) adaln_idx[i]=0;  /* all same timestep/modality */
    float rotary_cos[SL*RD], rotary_sin[SL*RD];
    for (i=0;i<SL*RD;i++){ rotary_cos[i]=cosf((float)i*0.1f); rotary_sin[i]=sinf((float)i*0.1f); }
    /* Scratch: q[SL,IH], k[SL,IH], v[SL,IH], scores[NH,SL,SL], attn_out[SL,IH] */
    size_t scratch_sz = (size_t)SL*IH*3 + (size_t)NH*SL*SL + (size_t)SL*IH;
    float *scratch = malloc(scratch_sz * sizeof(float));
    if (!scratch){ printf("FAIL scratch alloc\n"); return 1; }
    wubumm_h3block_forward(b, x, temb, adaln_idx, rotary_cos, rotary_sin, SL, RD, scratch);
    int finite=1, nz=0; double rms=0;
    for (i=0;i<SL*H;i++){ if(!isfinite(x[i]))finite=0; if(x[i]!=0)nz++; rms+=x[i]*x[i]; }
    rms=sqrt(rms/(SL*H));
    printf("out finite=%d nonzero=%d rms=%f\n",finite,nz,rms);
    free(x); free(scratch);
    wubumm_h3block_close(b);
    free(to_q);free(to_k);free(to_v);free(to_out);free(nq_w);free(nk_w);
    free(ff1);free(ff2);free(ffg);free(adaln_w);free(adaln_b);free(norm1_w);free(norm2_w);
    if (finite && nz>0 && rms>0 && rms<100){ printf("ALL PASSED\n"); return 0; }
    printf("FAILED\n"); return 1;
}
