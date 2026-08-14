/*
 * test_model_real.c — WuBuMM engine: FULL 36-layer model forward on real
 * Music3 8B Qwen3 weights, producing next-token logits.
 *
 * Loads all layers (weights stored F32, ~34GB), embeds a real token, runs
 * the full stack through our AVX2 kernels, and reports the argmax logit.
 * This is real native generation from OUR engine — no Python.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "wubumm_st.h"
#include "wubumm_model.h"

static const char *DIR = "D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model";
static const char *INDEX = "D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model/model.safetensors.index.json";

#define HIDDEN 4096
#define LAYERS 36
#define QH 32
#define KVH 8
#define HD 128
#define FFN 12288
#define VOCAB 200000
#define MAXCTX 16

static char *shard_for(const char *tensor) {
    FILE *f = fopen(INDEX, "rb"); if (!f) return NULL;
    fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
    char *js=(char*)malloc(sz+1); if(!js){fclose(f);return NULL;}
    fread(js,1,sz,f); js[sz]=0; fclose(f);
    char key[2048]; snprintf(key,sizeof key,"\"%s\":",tensor);
    char *pos=strstr(js,key); char *result=NULL;
    if(pos){ pos+=strlen(key); while(*pos==' '||*pos=='\t')pos++;
        if(*pos=='"'){ pos++; char *end=strchr(pos,'"');
            if(end){ char shard[512]; int n=(int)(end-pos); snprintf(shard,sizeof shard,"%.*s",n,pos);
                result=(char*)malloc(strlen(DIR)+strlen(shard)+2);
                snprintf(result,strlen(DIR)+strlen(shard)+2,"%s/%s",DIR,shard); } } }
    free(js); return result;
}

static float *load_f32(const char *tensor, uint64_t *n_el, int verbose) {
    fprintf(stderr,"[dbg] load %s: shard_for...\n", tensor);
    char *shard=shard_for(tensor); if(!shard){fprintf(stderr,"[dbg]   no shard\n");return NULL;}
    fprintf(stderr,"[dbg]   open %s\n", shard);
    wst_ctx_t *ctx=wst_open(shard); free(shard);
    if(!ctx){fprintf(stderr,"[dbg]   open FAILED\n");return NULL;}
    fprintf(stderr,"[dbg]   find tensor...\n");
    const wst_tensor_t *t=wst_find_tensor(ctx,tensor);
    if(!t){ wst_close(ctx); fprintf(stderr,"[dbg]   tensor missing\n"); return NULL; }
    fprintf(stderr,"[dbg]   malloc %llu els...\n",(unsigned long long)t->n_elements);
    float *buf=(float*)malloc((size_t)t->n_elements*sizeof(float));
    if(!buf || !wst_read_tensor_f32(ctx,t,buf)){ free(buf); wst_close(ctx); fprintf(stderr,"[dbg]   read FAILED\n"); return NULL; }
    if(n_el)*n_el=t->n_elements;
    if(verbose) printf("  + %s (%llu)\n", tensor, (unsigned long long)t->n_elements);
    fprintf(stderr,"[dbg]   done %s\n", tensor);
    wst_close(ctx); return buf;
}

static int failures=0;
#define CHECK(c,n) do{ if(c)printf("  [PASS] %s\n",n); else{printf("  [FAIL] %s\n",n);failures++;} }while(0)

int main(void) {
    fprintf(stderr, "[dbg] main enter\n");
    printf("== WuBuMM engine: FULL 36-layer model, real weights ==\n"); fflush(stdout);
    FILE *probe=fopen(INDEX,"rb");
    if(!probe){ printf("  SKIP: language_model index not present\n"); return 0; }
    fclose(probe);
    fprintf(stderr, "[dbg] index ok\n");

    const int PER_c = 9;
    /* block_w[layers][PER] — one contiguous array */
    float **all=(float**)malloc((size_t)LAYERS*PER_c*sizeof(float*));
    float *kc=(float*)calloc((size_t)KVH*MAXCTX*HD,sizeof(float));
    float *vc=(float*)calloc((size_t)KVH*MAXCTX*HD,sizeof(float));

    uint64_t ne=0;
    float *emb=load_f32("model.embed_tokens.weight",&ne,1);
    float *fin=load_f32("model.norm.weight",&ne,1);
    float *lmh=load_f32("lm_head.weight",&ne,1);
    CHECK(emb&&fin&&lmh, "embed/norm/lm_head loaded");
    if(!emb||!fin||!lmh) return 1;

    const char *names[9] = {
        "self_attn.q_proj.weight","self_attn.k_proj.weight","self_attn.v_proj.weight","self_attn.o_proj.weight",
        "mlp.gate_proj.weight","mlp.up_proj.weight","mlp.down_proj.weight",
        "input_layernorm.weight","post_attention_layernorm.weight"};
    printf("  loading %d layers x %d tensors...\n", LAYERS, 9);
    int loaded=0;
    for(int l=0;l<LAYERS;l++){
        for(int p=0;p<9;p++){
            char tn[512]; snprintf(tn,sizeof tn,"model.layers.%d.%s",l,names[p]);
            float *w=load_f32(tn,NULL,0);
            all[l*9+p]=w;
            if(w) loaded++;
        }
    }
    CHECK(loaded==LAYERS*9, "all 36x9 = 324 weight tensors loaded");
    if(loaded!=LAYERS*9){ printf("  loaded %d\n",loaded); return 1; }

    wubumm_model_t *model=wubumm_model_init(HIDDEN,LAYERS,QH,KVH,HD,FFN,VOCAB,MAXCTX,
        (const float**)all, emb, fin, lmh, kc, vc);
    CHECK(model!=NULL,"model init (36 blocks)");

    /* real token embedding */
    float *x=(float*)malloc((size_t)HIDDEN*sizeof(float));
    memcpy(x, emb + 5*(size_t)HIDDEN, (size_t)HIDDEN*sizeof(float));

    double t0; struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts); t0=ts.tv_sec+ts.tv_nsec/1e9;
    wubumm_model_forward(model, x, 0);
    clock_gettime(CLOCK_MONOTONIC,&ts); double t1=ts.tv_sec+ts.tv_nsec/1e9;
    printf("  36-layer decode took %.3f s\n", t1-t0);

    int finite=1; for(int i=0;i<HIDDEN;i++) if(!isfinite(x[i])) finite=0;
    CHECK(finite,"full-model forward finite");

    float *logits=wubumm_model_logits(model, x);
    CHECK(logits!=NULL,"logits computed");
    /* argmax */
    int argmax=0; float mx=-INFINITY; int finite_l=1;
    for(int i=0;i<VOCAB;i++){ if(!isfinite(logits[i])) finite_l=0; if(logits[i]>mx){mx=logits[i];argmax=i;} }
    printf("  next-token argmax = %d, logit = %.4f, finite=%d\n", argmax, mx, finite_l);
    CHECK(finite_l, "logits finite over vocab");
    CHECK(argmax>=0 && argmax<VOCAB, "argmax in vocab range");

    wubumm_model_close(model);
    for(int i=0;i<LAYERS*9;i++) free(all[i]);
    free(all); free(emb); free(fin); free(lmh); free(x); free(kc); free(vc);

    printf("\n%s (%d failures)\n", failures==0?"ALL PASSED":"FAILURES", failures);
    return failures==0?0:1;
}
