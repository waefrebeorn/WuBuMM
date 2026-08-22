/* 1-REAL-block test at H=4096 with REAL Music3 layer-L weights.
 * Usage: c_llm_block_real.exe <layer>
 * Loads layer-L via wubumm_st, embeds token 0, runs ONE block, dumps hidden.
 * Cosine vs ref_block_real.py <layer> must be ~1.0.
 * Build: gcc -O2 -mavx2 -mfma -I src tools/compare/c_llm_block_real.c \
 *   src/wubumm_qwen3.c src/wubumm_gqa.c src/wubumm_rmsnorm.c \
 *   src/wubumm_matmul.c src/wubumm_folded.c src/wubumm_st.c src/wubumm_nf4.c \
 *   -lm -fopenmp -o build/c_llm_block_real.exe */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_qwen3.h"
#include "wubumm_st.h"
#include "wubumm_rmsnorm.h"

#define H 4096
#define QH 32
#define KVH 8
#define HD 128
#define FFN 12288
#define MAXCTX 512
#define MODEL_DIR "D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model"
#define INDEX MODEL_DIR "/model.safetensors.index.json"

static char *shard_for(const char *tensor) {
    FILE *f=fopen(INDEX,"rb"); if(!f) return NULL;
    fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
    char *js=malloc(sz+1); fread(js,1,sz,f); js[sz]=0; fclose(f);
    char key[1024]; snprintf(key,sizeof key,"\"%s\":",tensor);
    char *pos=strstr(js,key), *res=NULL;
    if(pos){ pos+=strlen(key); while(*pos==' '||*pos=='\t')pos++;
        if(*pos=='"'){ pos++; char *end=strchr(pos,'"');
            if(end){ size_t n=end-pos; char sh[512]; snprintf(sh,sizeof sh,"%.*s",(int)n,pos);
                res=malloc(strlen(MODEL_DIR)+n+2); snprintf(res,strlen(MODEL_DIR)+n+2,"%s/%s",MODEL_DIR,sh);}}}
    free(js); return res;
}
static float *load_t(const char *tensor, long *n){
    char *sh=shard_for(tensor); if(!sh){fprintf(stderr,"no shard %s\n",tensor);exit(1);}
    wst_ctx_t *c=wst_open(sh); free(sh); if(!c){fprintf(stderr,"open %s\n",tensor);exit(1);}
    const wst_tensor_t *t=wst_find_tensor(c,tensor); if(!t){fprintf(stderr,"miss %s\n",tensor);exit(1);}
    float *b=malloc((size_t)t->n_elements*4); wst_read_tensor_f32(c,t,b);
    if(n)*n=t->n_elements; wst_close(c); return b;
}
static float *load_t_f(const char *name, int layer){
    char tn[128]; snprintf(tn,sizeof tn,"model.layers.%d.%s", layer, name);
    return load_t(tn, NULL);
}

int main(int argc, char **argv){
    int LAY = (argc>1)? atoi(argv[1]) : 0;
    char tn[128];
    float *Wq=load_t_f("self_attn.q_proj.weight", LAY);
    float *Wk=load_t_f("self_attn.k_proj.weight", LAY);
    float *Wv=load_t_f("self_attn.v_proj.weight", LAY);
    float *Wo=load_t_f("self_attn.o_proj.weight", LAY);
    float *W1=load_t_f("mlp.gate_proj.weight", LAY);
    float *W3=load_t_f("mlp.up_proj.weight", LAY);
    float *W2=load_t_f("mlp.down_proj.weight", LAY);
    float *n1=load_t_f("input_layernorm.weight", LAY);
    float *n2=load_t_f("post_attention_layernorm.weight", LAY);
    float *qn=load_t_f("self_attn.q_norm.weight", LAY);
    float *kn=load_t_f("self_attn.k_norm.weight", LAY);
    float *embed=load_t("model.embed_tokens.weight", NULL);
    float *kc=calloc((size_t)KVH*MAXCTX*HD,4), *vc=calloc((size_t)KVH*MAXCTX*HD,4);
    wubumm_qwen3_t *blk=wubumm_qwen3_init_ex(H,QH,KVH,HD,FFN,MAXCTX,
        Wq,Wk,Wv,Wo,W1,W3,W2,n1,n2,qn,kn,1000000.0f,kc,vc);
    if(!blk){fprintf(stderr,"init fail\n");return 1;}
    long tok=151644;
    float *x=malloc(H*4); memcpy(x, embed+(size_t)tok*H, H*4);
    wubumm_qwen3_forward(blk, x, 0);  /* 1 block, 1 token, pos 0 */
    char out[256]; snprintf(out,sizeof out,"build/c_block_real_L%d.bin",LAY);
    FILE *fo=fopen(out,"wb"); fwrite(x,4,H,fo); fclose(fo);
    printf("c_block_real L%d wrote %s hidden[0]=%.5f\n", LAY, out, x[0]);
    return 0;
}
