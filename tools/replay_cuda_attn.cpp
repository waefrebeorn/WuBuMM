#include <cstdio>
#include <cstdlib>
#include "cuda_h3_attn.h"

int main() {
    const int N = 884, H = 56, D = 128;
    const int VIDEO_START = 100;
    const size_t n = (size_t)N*H*D;
    float *q=(float*)malloc(n*4), *k=(float*)malloc(n*4), *v=(float*)malloc(n*4),
          *o=(float*)malloc(n*4), *ref=(float*)malloc(n*4);
    FILE *f=fopen("build/c_q_post_rope.bin","rb"); fread(q,4,n,f); fclose(f);
    f=fopen("build/c_k_post_rope.bin","rb"); fread(k,4,n,f); fclose(f);
    f=fopen("build/c_v.bin","rb"); fread(v,4,n,f); fclose(f);
    f=fopen("build/c_attn_buf.bin","rb"); fread(ref,4,n,f); fclose(f);
    int rc = cuda_h3_attn_f32(q,k,v,o,N,H,D);
    printf("CUDA_ATTN_REPLAY rc=%d\n", rc);
    const size_t video_n = (size_t)(N-VIDEO_START)*H*D;
    const float *ov = o + (size_t)VIDEO_START*H*D;
    double dot=0,na=0,nb=0; float md=0;
    for (size_t i=0;i<video_n;i++) {
        dot += ov[i]*ref[i]; na += ov[i]*ov[i]; nb += ref[i]*ref[i];
        float d=fabsf(ov[i]-ref[i]); if(d>md) md=d;
    }
    printf("CUDA_ATTN_REPLAY_ORACLE cos=%.6f maxdiff=%.6f ref_rms=%.3f out_rms=%.3f\n",
           dot/(sqrt(na*nb)), md, sqrt(nb/n), sqrt(na/n));
    return 0;
}
