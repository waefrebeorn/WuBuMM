/* FAST 1-block Qwen3 integration test — synthetic deterministic weights,
 * mirrors ref_block1.py exactly. Runs in <1s (no model load).
 * If C output matches build/ref_block1.bin (cosine ~1.0), the engine
 * integration (call order, indexing, residual, rope, qk-norm, gqa, swiglu)
 * is correct. Build:
 *   gcc -O2 -mavx2 -mfma -I src tools/compare/c_llm_block1.c \
 *     src/wubumm_qwen3.c src/wubumm_gqa.c src/wubumm_rmsnorm.c \
 *     src/wubumm_matmul.c src/wubumm_folded.c -lm -fopenmp -o build/c_llm_block1.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "wubumm_qwen3.h"
#include "wubumm_rmsnorm.h"

#define H 64
#define QH 4
#define KVH 2
#define HD 16
#define FFN 128
#define SEQ 3
#define ROPE 1000000.0f

static float *load_f32_file(const char *path, long n) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    float *b = malloc((size_t)n * 4);
    if (fread(b, 4, n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", path); free(b); fclose(f); return NULL; }
    fclose(f);
    return b;
}

int main(void) {
    float *Wq = load_f32_file("build/w_Wq.bin", QH*HD*H);
    float *Wk = load_f32_file("build/w_Wk.bin", KVH*HD*H);
    float *Wv = load_f32_file("build/w_Wv.bin", KVH*HD*H);
    float *Wo = load_f32_file("build/w_Wo.bin", H*QH*HD);
    float *W1 = load_f32_file("build/w_W1.bin", FFN*H);
    float *W3 = load_f32_file("build/w_W3.bin", FFN*H);
    float *W2 = load_f32_file("build/w_W2.bin", H*FFN);
    float *n1 = load_f32_file("build/w_n1.bin", H);
    float *n2 = load_f32_file("build/w_n2.bin", H);
    float *qn = load_f32_file("build/w_qn.bin", HD);
    float *kn = load_f32_file("build/w_kn.bin", HD);
    if (!Wq||!Wk||!Wv||!Wo||!W1||!W3||!W2||!n1||!n2||!qn||!kn){
        fprintf(stderr,"weight load failed\n"); return 1;
    }
    float *kc = calloc((size_t)KVH*SEQ*HD, 4);
    float *vc = calloc((size_t)KVH*SEQ*HD, 4);
    wubumm_qwen3_t *blk = wubumm_qwen3_init_ex(
        H, QH, KVH, HD, FFN, SEQ, Wq, Wk, Wv, Wo, W1, W3, W2,
        n1, n2, qn, kn, ROPE, kc, vc);
    if (!blk){ fprintf(stderr,"init fail\n"); return 1; }
    float *Xall = load_f32_file("build/w_Xall.bin", H*SEQ);
    if (!Xall){ fprintf(stderr,"need w_Xall.bin\n"); return 1; }
    float *x = malloc(H*4);
    for (int t = 0; t < SEQ; t++) {
        memcpy(x, Xall + (size_t)t*H, H*4);
        wubumm_qwen3_forward(blk, x, t);  /* prefill: pos = t, cache each */
    }
    FILE *fo = fopen("build/c_block1.bin","wb");
    fwrite(x, 4, H, fo); fclose(fo);
    printf("c_block1 (3-token prefill) wrote H=%d hidden[0]=%.6f\n", H, x[0]);
    return 0;
}
