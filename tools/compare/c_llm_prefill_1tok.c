/* c_llm_prefill.c — full 36-layer Qwen3-8B prefill in C11, dumps last hidden.
 * Loads weights from the ORIGINAL safetensors (all 36 layers) via wubumm_st,
 * uses wubumm_qwen3_init_ex (RoPE + QK-norm), embeds 01_tokens.bin (same input
 * the reference used), runs prefill, writes last-position hidden [4096] for
 * cosine comparison vs reference_outputs/02_llm_prefill_hidden.bin.
 * Build: gcc -O2 -mavx2 -mfma -I src c_llm_prefill.c src/wubumm_qwen3.c \
 *   src/wubumm_gqa.c src/wubumm_rmsnorm.c src/wubumm_matmul.c src/wubumm_folded.c \
 *   src/wubumm_st.c src/wubumm_nf4.c -lm -fopenmp -o build/c_llm_prefill.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_qwen3.h"
#include "wubumm_st.h"
#include "wubumm_rmsnorm.h"

extern int g_dbg_dump, g_dbg_layer;

#define H 4096
#define QH 32
#define KVH 8
#define HD 128
#define FFN 12288
#define NL 36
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

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    FILE *ft=fopen("D:/WuBuMM_build/reference_outputs/01_tokens.bin","rb");
    if(!ft){fprintf(stderr,"need 01_tokens.bin\n");return 1;}
    fseek(ft,0,SEEK_END); int64_t tcount=ftell(ft)/4; fseek(ft,0,SEEK_SET);
    float *tf=malloc((size_t)tcount*4); fread(tf,4,(size_t)tcount,ft); fclose(ft);
    int64_t *toks=malloc((size_t)tcount*8);
    for (int64_t i=0;i<tcount;i++) toks[i]=(int64_t)tf[i];
    free(tf);
    printf("tokens: %lld\n", (long long)tcount);

    float *embed = load_t("model.embed_tokens.weight", NULL);
    float *model_norm = load_t("model.norm.weight", NULL);
    (void)model_norm;
    fprintf(stderr, "DBG embed[0]=%.4f toks0=%lld\n", embed[0], (long long)toks[0]);

    wubumm_qwen3_t *blocks[NL];
    float *L1w1 = NULL, *L1n2 = NULL, *L1wq = NULL, *L1w2 = NULL;
    float l1w1snap[8], l1n2snap[8], l1wqsnap[8], l1w2snap[8];
    char tn[128];
    for (int l=0;l<NL;l++){
        sprintf(tn,"model.layers.%d.self_attn.q_proj.weight",l); float *wq=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.self_attn.k_proj.weight",l); float *wk=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.self_attn.v_proj.weight",l); float *wv=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.self_attn.o_proj.weight",l); float *wo=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.self_attn.q_norm.weight",l); float *qn=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.self_attn.k_norm.weight",l); float *kn=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.mlp.gate_proj.weight",l); float *w1=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.mlp.up_proj.weight",l); float *w3=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.mlp.down_proj.weight",l); float *w2=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.input_layernorm.weight",l); float *n1=load_t(tn,NULL);
        sprintf(tn,"model.layers.%d.post_attention_layernorm.weight",l); float *n2=load_t(tn,NULL);
        float *kc=calloc((size_t)KVH*MAXCTX*HD*2,4), *vc=calloc((size_t)KVH*MAXCTX*HD*2,4);
        blocks[l]=wubumm_qwen3_init_ex(H,QH,KVH,HD,FFN,MAXCTX,wq,wk,wv,wo,w1,w3,w2,n1,n2,qn,kn,1000000.0f,kc,vc);
        if(!blocks[l]){fprintf(stderr,"init fail L%d\n",l);return 1;}
        if(l==1){ L1w1=w1; memcpy(l1w1snap,w1,8*4);
                  L1n2=n2; memcpy(l1n2snap,n2,8*4);
                  L1wq=wq; memcpy(l1wqsnap,wq,8*4);
                  L1w2=w2; memcpy(l1w2snap,w2,8*4);
                  double s=0; for(long i=0;i<4096;i++) s+=n2[i]*n2[i];
                  fprintf(stderr,"DBG L1 n2 first4=[%.5f,%.5f,%.5f,%.5f] rms=%.5f\n", n2[0],n2[1],n2[2],n2[3], sqrtf((float)(s/4096))); }
    }
    printf("loaded %d layers (RoPE+QK-norm ON)\n", NL);

    g_dbg_dump = 1;  /* always dump per-layer stages */
    g_dbg_layer = -1;
    extern int g_cur_layer;

    /* Corruption probe: snapshot L1's gate_proj (w1) weight content (harness owns ptr) */
    float *x=malloc(H*4*2), *hidden=malloc(H*4);
    for (int64_t t=0;t<1;t++){
        memcpy(x, embed+(size_t)toks[t]*H, H*4);
        int maxL = (argc>2)? atoi(argv[2]) : NL;
        for (int l=0;l<NL && l<maxL;l++){
            g_cur_layer = l;
            wubumm_qwen3_forward(blocks[l], x, (int)t);
            if (l==0) {
                if (L1w1 && memcmp(l1w1snap, L1w1, 8*4)) fprintf(stderr,">>> CORRUPT L1 w1\n");
                if (L1n2) { FILE *df=fopen("build/l1_n2.bin","wb"); fwrite(L1n2,4,H,df); fclose(df); }
                if (L1wq && memcmp(l1wqsnap, L1wq, 8*4)) fprintf(stderr,">>> CORRUPT L1 wq\n");
                if (L1w2 && memcmp(l1w2snap, L1w2, 8*4)) fprintf(stderr,">>> CORRUPT L1 w2\n");
            }
            if (t==0){ double nn=0; for(int i=0;i<H;i++) nn+=x[i]*x[i]; fprintf(stderr,"after L%d norm=%.3f\n", l, sqrtf((float)nn)); }
        }
        memcpy(hidden, x, H*4);
    }
    /* Reference 02_llm_prefill_hidden = llm.model(...).last_hidden_state (PRE final
     * model.norm). Do NOT apply model_norm here. eps in blocks matches config 1e-6. */
    /* wubumm_rmsnorm(hidden, model_norm, H, 1e-5f); */
    FILE *fo=fopen("build/c_llm_prefill_out.bin","wb"); fwrite(hidden,4,H,fo); fclose(fo);
    printf("wrote build/c_llm_prefill_out.bin  hidden[0]=%.5f\n", hidden[0]);
    return 0;
}
