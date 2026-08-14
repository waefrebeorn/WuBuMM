/*
 * test_flow_real.c — WuBuMM engine: flow-matching transformer block on REAL
 * Music3 2.4B denoiser weights. Loads transformer_blocks.0 from the actual
 * shard and runs one forward through our AVX2 kernels.
 *
 * Config (transformer/config.json): d=2048 (condition_dim), inner=8192,
 * n_heads=32, head_dim=64 (to_q [2048,2048] = 32x64), ff_in [16384, 2048].
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "wubumm_st.h"
#include "wubumm_flowblock.h"

static const char *SHARD = "D:/1aivoice/WuBuMM/models/MiniMax-Music3/transformer/diffusion_pytorch_model-00001-of-00002.safetensors";

static float *load_f32(const char *tensor, uint64_t *n_out) {
    wst_ctx_t *ctx = wst_open(SHARD);
    if (!ctx) return NULL;
    const wst_tensor_t *t = wst_find_tensor(ctx, tensor);
    if (!t) { wst_close(ctx); return NULL; }
    float *buf = (float*)malloc((size_t)t->n_elements * sizeof(float));
    if (!buf || !wst_read_tensor_f32(ctx, t, buf)) { free(buf); wst_close(ctx); return NULL; }
    if (n_out) *n_out = t->n_elements;
    wst_close(ctx);
    return buf;
}

int main(void) {
    printf("== WuBuMM engine: flow-matching block on REAL Music3 transformer ==\n"); fflush(stdout);
    FILE *probe = fopen(SHARD, "rb");
    if (!probe) { printf("  SKIP: transformer shard not present\n"); return 0; }
    fclose(probe);

    const int D=2048, INNER=8192, NH=32, KV=32, HD=64, MC=64;
    uint64_t n;
    float *to_q = load_f32("transformer_blocks.0.attn.to_q.weight", &n);
    float *to_k = load_f32("transformer_blocks.0.attn.to_k.weight", &n);
    float *to_v = load_f32("transformer_blocks.0.attn.to_v.weight", &n);
    float *to_out = load_f32("transformer_blocks.0.attn.to_out.0.weight", &n);
    float *ff_in = load_f32("transformer_blocks.0.ff_in.weight", &n);
    float *ff_out = load_f32("transformer_blocks.0.ff_out.weight", &n);
    float *n1w = load_f32("transformer_blocks.0.norm1.weight", &n);
    float *n1b = load_f32("transformer_blocks.0.norm1.bias", &n);
    float *n2w = load_f32("transformer_blocks.0.norm2.weight", &n);
    float *n2b = load_f32("transformer_blocks.0.norm2.bias", &n);
    float *fib = load_f32("transformer_blocks.0.ff_in.bias", &n);
    float *fob = load_f32("transformer_blocks.0.ff_out.bias", &n);
    float *t1 = load_f32("time_embed.linear_1.weight", &n);
    if (!to_q || !to_k || !to_v || !to_out || !ff_in || !ff_out ||
        !n1w || !n1b || !n2w || !n2b || !fib || !fob || !t1) {
        printf("  FAIL: weight load\n"); return 1;
    }
    printf("  loaded block-0 weights (to_q n=%llu, ff_in n=%llu)\n",
           (unsigned long long)D*D, (unsigned long long)2*INNER*D); fflush(stdout);

    float *kc = (float*)calloc((size_t)KV*MC*HD, sizeof(float));
    float *vc = (float*)calloc((size_t)KV*MC*HD, sizeof(float));
    wubumm_flowblock_t *b = wubumm_flowblock_init(D, INNER, NH, KV, HD, 32, MC,
        to_q,to_k,to_v,to_out, ff_in,ff_out, fib,fob, n1w,n1b,n2w,n2b, kc,vc);
    if (!b) { printf("  FAIL: flowblock init\n"); return 1; }

    /* synthetic latent frame + time embedding */
    float *x = (float*)malloc((size_t)D*sizeof(float));
    float *t = (float*)malloc((size_t)D*sizeof(float));
    srand(42);
    for (int i=0;i<D;i++) x[i] = (float)(rand()%200)/100.0f - 1.0f;   /* ~[-1,1] */
    for (int i=0;i<D;i++) t[i] = 0.05f;

    double t0; struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); t0=ts.tv_sec+ts.tv_nsec/1e9;
    wubumm_flowblock_forward(b, x, t, D, 0);
    clock_gettime(CLOCK_MONOTONIC,&ts); double el=ts.tv_sec+ts.tv_nsec/1e9 - t0;

    int finite=1, nz=0; double rms=0;
    for (int i=0;i<D;i++){ if(!isfinite(x[i])) finite=0; if(x[i]!=0) nz++; rms += x[i]*x[i]; }
    rms = sqrt(rms/D);
    printf("  flowblock fwd (d=2048) took %.4f s\n", el);
    printf("  out RMS=%.4f nonzero=%d finite=%d\n", rms, nz, finite);
    printf("  %s\n", (finite && nz>0 && rms>0 && rms<1000) ? "ALL PASSED" : "FAILED");

    wubumm_flowblock_close(b);
    free(to_q);free(to_k);free(to_v);free(to_out);free(ff_in);free(ff_out);
    free(n1w);free(n1b);free(n2w);free(n2b);free(t1);free(x);free(t);free(kc);free(vc);
    return (finite && nz>0 && rms>0 && rms<1000) ? 0 : 1;
}
