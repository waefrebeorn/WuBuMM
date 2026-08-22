/*
 * verify_llm_36.c — fast 1-token, 36-layer Qwen3-8B (Music3 LLM) correctness gate.
 * Loads REAL Music3 LLM weights from safetensors via wubumm_st (F32), uses
 * wubumm_qwen3_init_ex (RoPE + QK-norm), embeds ONE token (151644), runs all 36
 * blocks, dumps the post-36-layer hidden. Cosine vs PyTorch reference
 * (tools/compare/ref_36_1tok.py) must be >= 0.99.
 *
 * FIX UNDER TEST: each layer gets its OWN KV cache band. The original code
 * allocated kc/vc ONCE and passed the same pointer to every block -> all 36
 * layers shared one cache -> layer L clobbered layer 0..L-1's keys -> the
 * 36-layer prefill explosion (norm 95240 vs ref 66). Single-block passed only
 * because one layer touches the cache.
 *
 * Build: gcc -O2 -mavx2 -mfma -I src tools/verify_llm_36.c \
 *   src/wubumm_qwen3.c src/wubumm_gqa.c src/wubumm_rmsnorm.c src/wubumm_matmul.c \
 *   src/wubumm_folded.c src/wubumm_st.c src/wubumm_nf4.c -lm -fopenmp -o build/verify_llm_36.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/stat.h>
#include "wubumm_qwen3.h"
#include "wubumm_st.h"
#include "wubumm_rmsnorm.h"

extern int g_dbg_dump, g_dbg_layer, g_cur_layer;

#define H 4096
#define QH 32
#define KVH 8
#define HD 128
#define FFN 12288
#define NL 36
#define MAXCTX 512
#define MODEL_DIR "D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model"
#define INDEX MODEL_DIR "/model.safetensors.index.json"
#define OUT_DIR "E:/WuBuMM/verify"

static char *shard_for(const char *tensor) {
    FILE *f=fopen(INDEX,"rb"); if(!f) return NULL;
    fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
    char *js=malloc(sz+1); fread(js,1,sz,f); js[sz]=0; fclose(f);
    char key[1024]; snprintf(key,sizeof key,"\"%s\":",tensor);
    char *pos=strstr(js,key), *res=NULL;
    if(pos){ pos+=strlen(key); while(*pos==' '||*pos=='\t')pos++;
        if(*pos=='"'){ pos++; char *end=strchr(pos,'"');
            if(end){ size_t n=end-pos; char sh[512]; snprintf(sh,sizeof sh,"%.*s",(int)n,pos);
                res=malloc(strlen(MODEL_DIR)+strlen(sh)+2);
                snprintf(res,strlen(MODEL_DIR)+strlen(sh)+2,"%s/%s",MODEL_DIR,sh); } } }
    free(js); return res;
}
static float *load_t(const char *tensor, long *n) {
    char *sh=shard_for(tensor); if(!sh){fprintf(stderr,"no shard %s\n",tensor);exit(1);}
    wst_ctx_t *c=wst_open(sh); free(sh); if(!c){fprintf(stderr,"open %s\n",tensor);exit(1);}
    const wst_tensor_t *t=wst_find_tensor(c,tensor); if(!t){fprintf(stderr,"miss %s\n",tensor);exit(1);}
    float *b=malloc((size_t)t->n_elements*4); wst_read_tensor_f32(c,t,b);
    if(n)*n=t->n_elements; wst_close(c); return b;
}

static float cosine(const float *a, const float *b, long n){
    double d=0,na=0,nb=0;
    for(long i=0;i<n;i++){ d+=(double)a[i]*b[i]; na+=(double)a[i]*a[i]; nb+=(double)b[i]*b[i]; }
    return (float)(d/(sqrt(na)*sqrt(nb)+1e-20));
}

int main(void){
    setvbuf(stdout, NULL, _IONBF, 0);
#ifdef _WIN32
    mkdir(OUT_DIR);
#else
    mkdir(OUT_DIR, 0755);
#endif
    g_dbg_dump = 1;  /* dump per-stage for L0/L1 */

    /* input token */
    int64_t tok=151644;
    float *embed = load_t("model.embed_tokens.weight", NULL);
    float *model_norm = load_t("model.norm.weight", NULL);
    (void)model_norm;

    wubumm_qwen3_t *blocks[NL];
    for (int l=0;l<NL;l++){
        char tn[128];
        sprintf(tn,"model.layers.%d.self_attn.q_proj.weight",l); float *wq=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.self_attn.k_proj.weight",l); float *wk=load_t(tn,NULL);
        if (l==0) fprintf(stderr,"DBG wk[0..3]=%.5f %.5f %.5f %.5f  wkptr=%p\n", wk[0],wk[1],wk[2],wk[3], (void*)wk);
        sprintf(tn,"model.layers.%d.self_attn.v_proj.weight",l); float *wv=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.self_attn.o_proj.weight",l); float *wo=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.self_attn.q_norm.weight",l); float *qn=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.self_attn.k_norm.weight",l); float *kn=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.mlp.gate_proj.weight",l); float *w1=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.mlp.up_proj.weight",l); float *w3=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.mlp.down_proj.weight",l); float *w2=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.input_layernorm.weight",l); float *n1=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.post_attention_layernorm.weight",l); float *n2=load_t(tn,NULL);
        /* FIX: per-layer KV cache band (each layer its own [kv][max_ctx][hd]) */
        float *kc=calloc((size_t)KVH*MAXCTX*HD, sizeof(float));
        float *vc=calloc((size_t)KVH*MAXCTX*HD, sizeof(float));
        blocks[l]=wubumm_qwen3_init_ex(H,QH,KVH,HD,FFN,MAXCTX,wq,wk,wv,wo,w1,w3,w2,n1,n2,qn,kn,1000000.0f,kc,vc);
        if(!blocks[l]){fprintf(stderr,"init fail L%d\n",l);return 1;}
    }
    printf("loaded %d layers (RoPE+QK-norm ON, per-layer KV cache)\n", NL);

    float *x=malloc(H*sizeof(float));
    memcpy(x, embed+(size_t)tok*H, H*sizeof(float));
    for (int l=0;l<NL;l++){
        g_cur_layer = (l<2)? l : -1;   /* dump L0 and L1 only (standard gate) */
        wubumm_qwen3_forward(blocks[l], x, 0);
        { double nn=0; for(int i=0;i<H;i++) nn+=x[i]*x[i];
          fprintf(stderr,"after L%d norm=%.4f\n", l, sqrtf((float)nn)); }
    }
    /* post-36-layer hidden (PRE final model.norm, matches ref) */
    FILE *fo=fopen(OUT_DIR "/c_llm_36_out.bin","wb"); fwrite(x,4,H,fo); fclose(fo);

    /* cosine vs PyTorch reference if present */
    char rp[512]; snprintf(rp,sizeof rp,"%s/ref.bin",OUT_DIR);
    FILE *rf=fopen(rp,"rb");
    if(rf){ float *ref=malloc(H*4); fread(ref,4,H,rf); fclose(rf);
        float c=cosine(x,ref,H);
        printf("COSINE(c_out vs pytorch_ref) = %.6f  %s\n", c, (c>=0.99?"OK":"DIVERGED"));
    } else {
        printf("wrote %s/c_llm_36_out.bin (no ref.bin present to compare)\n", OUT_DIR);
    }
    printf("hidden[0]=%.5f\n", x[0]);
    return 0;
}
