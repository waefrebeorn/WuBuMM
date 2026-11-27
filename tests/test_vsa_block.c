#include <stdio.h>
#include <stdlib.h>
#include "wubumm_h3block_vsa.h"

int main() {
    int H=5376, IH=7168, HD=128, FD=14336, TD=8;
    float *to_q = calloc((size_t)IH*H, sizeof(float));
    float *to_k = calloc((size_t)IH*H, sizeof(float));
    float *to_v = calloc((size_t)IH*H, sizeof(float));
    float *to_out = calloc((size_t)H*IH, sizeof(float));
    float *nq = calloc(HD, sizeof(float));
    float *nk = calloc(HD, sizeof(float));
    float *ff1 = calloc((size_t)FD*H, sizeof(float));
    float *ff2 = calloc((size_t)H*FD, sizeof(float));
    float *ffg = calloc((size_t)FD*H, sizeof(float));
    float *aw = calloc((size_t)6*3*H*TD, sizeof(float));
    float *ab = calloc((size_t)6*3*H, sizeof(float));
    float *n1 = calloc(H, sizeof(float));
    float *n2 = calloc(H, sizeof(float));
    for (int i=0;i<HD;i++){nq[i]=1.0f;nk[i]=1.0f;}
    for (int i=0;i<H;i++){n1[i]=1.0f;n2[i]=1.0f;}
    printf("Calling wubumm_h3block_vsa_init...\n");
    wubumm_h3block_vsa_t *b = wubumm_h3block_vsa_init(H,56,HD,FD,TD,
        to_q,to_k,to_v,to_out,nq,nk,ff1,ff2,ffg,aw,ab,n1,n2,64,0.9f);
    printf("Init returned: %p\n", (void*)b);
    if (b) wubumm_h3block_vsa_close(b);
    free(to_q);free(to_k);free(to_v);free(to_out);free(nq);free(nk);
    free(ff1);free(ff2);free(ffg);free(aw);free(ab);free(n1);free(n2);
    printf("PASS\n");
    return 0;
}
