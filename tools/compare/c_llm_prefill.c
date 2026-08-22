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

static double sumsq(const float *v, long n){ double s=0; for(long i=0;i<n;i++) s+=(double)v[i]*v[i]; return s/(double)n; }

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

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    extern int g_dbg_dump, g_cur_layer;
    if (getenv("DBG")) { g_dbg_dump = 1; g_cur_layer = atoi(getenv("LAYER")?getenv("LAYER"):"0"); }
    FILE *ft=fopen("D:/WuBuMM_build/reference_outputs/01_tokens.bin","rb");
    if(!ft){fprintf(stderr,"need 01_tokens.bin\n");return 1;}
    fseek(ft,0,SEEK_END); int64_t tcount=ftell(ft)/4; fseek(ft,0,SEEK_SET);
    char *ntok=getenv("NTOK");
    if(ntok){ long n=atol(ntok); if(n>0 && n<tcount) tcount=n; }
    float *tf=malloc((size_t)tcount*4); fread(tf,4,(size_t)tcount,ft); fclose(ft);
    int64_t *toks=malloc((size_t)tcount*8);
    for (int64_t i=0;i<tcount;i++) toks[i]=(int64_t)tf[i];
    free(tf);
    printf("tokens: %lld\n", (long long)tcount);

    float *embed = load_t("model.embed_tokens.weight", NULL);
    float *model_norm = load_t("model.norm.weight", NULL);
    (void)model_norm;
    {
        FILE *ef=fopen("build/c_embed_tok0.bin","wb");
        fwrite(embed+(size_t)toks[0]*H, 4, H, ef); fclose(ef);
        double s=0; for(long i=0;i<H;i++) s+=(double)embed[(size_t)toks[0]*H+i]*embed[(size_t)toks[0]*H+i];
        fprintf(stderr,"DBG embed[0]=%.4f embed_rms=%.5f toks0=%lld\n", embed[(size_t)toks[0]*H], sqrtf((float)(s/H)), (long long)toks[0]);
    }

    wubumm_qwen3_t *blocks[NL];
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
        if (l==1) {
            FILE *nf=fopen("build/c_n1_L1.bin","wb"); fwrite(n1,4,H,nf); fclose(nf);
            FILE *nf2=fopen("build/c_n2_L1.bin","wb"); fwrite(n2,4,H,nf2); fclose(nf2);
            FILE *a1=fopen("build/c_w1_L1.bin","wb"); fwrite(w1,4,(size_t)FFN*H,a1); fclose(a1);
            FILE *a2=fopen("build/c_w2_L1.bin","wb"); fwrite(w2,4,(size_t)FFN*H,a2); fclose(a2);
            FILE *a3=fopen("build/c_w3_L1.bin","wb"); fwrite(w3,4,(size_t)FFN*H,a3); fclose(a3);
            FILE *b1=fopen("build/c_wq_L1.bin","wb"); fwrite(wq,4,(size_t)QH*HD*H,b1); fclose(b1);
            FILE *b2=fopen("build/c_wo_L1.bin","wb"); fwrite(wo,4,(size_t)QH*HD*H,b2); fclose(b2);
            fprintf(stderr,"DBG L1 n1[0]=%.6f n2[0]=%.6f w1[0]=%.6f w2[0]=%.6f w3[0]=%.6f wq[0]=%.6f wo[0]=%.6f\n",
                n1[0], n2[0], w1[0], w2[0], w3[0], wq[0], wo[0]);
        }
        float *kc=calloc((size_t)KVH*MAXCTX*HD,4), *vc=calloc((size_t)KVH*MAXCTX*HD,4);
        blocks[l]=wubumm_qwen3_init_ex(H,QH,KVH,HD,FFN,MAXCTX,wq,wk,wv,wo,w1,w3,w2,n1,n2,qn,kn,1000000.0f,kc,vc);
        if(!blocks[l]){fprintf(stderr,"init fail L%d\n",l);return 1;}
    }
    printf("loaded %d layers (RoPE+QK-norm ON)\n", NL);

    float *x=malloc(H*4), *hidden=malloc(H*4);
    for (int64_t t=0;t<tcount;t++){
        memcpy(x, embed+(size_t)toks[t]*H, H*4);
        for (int l=0;l<NL;l++){
            wubumm_qwen3_forward(blocks[l], x, (int)t);
            char ln[80]; snprintf(ln,sizeof ln,"build/c_t%02d_L%02d.bin",(int)t,l);
            FILE *lf=fopen(ln,"wb"); fwrite(x,4,H,lf); fclose(lf);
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
