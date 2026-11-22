/* Dense (non-VSA) H3 block 0 forward from h3_final.c's exact x0/temb.
 * Isolates whether VSA kernel or weight dequant causes full-forward divergence. */
#include "wubumm_h3block.h"
#include "wubumm_matmul.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define H 5376
#define HEADS 56
#define HD 128
#define INNER (HEADS * HD)
#define FFN 14336
#define TE 8
#define SEQ 4
#define MOD 3
#define ROT 96

static float *load(const char *name, long n) {
    const char *dir = getenv("H3REF_DIR"); if (!dir) dir = "build/h3ref_real";
    char p[512]; snprintf(p, sizeof p, "%s/%s.bin", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "ERR open %s\n", p); exit(1); }
    float *b = (float *)malloc((size_t)n * sizeof(float));
    if (fread(b, 4, (size_t)n, f) != (size_t)n) { fprintf(stderr, "ERR read %s\n", p); exit(1); }
    fclose(f); return b;
}

int main(void) {
    float *to_q = load("to_q", (long)INNER*H), *to_k = load("to_k", (long)INNER*H);
    float *to_v = load("to_v", (long)INNER*H), *to_out = load("to_out", (long)H*INNER);
    float *nq = load("nq", HD), *nk = load("nk", HD);
    float *ff1 = load("ff1", (long)FFN*H), *ff2 = load("ff2", (long)H*FFN), *ffg = load("ffg", (long)FFN*H);
    float *aw = load("adaln_w", (long)6*MOD*H*TE), *ab = load("adaln_b", (long)6*MOD*H);
    float *n1 = load("norm1", H), *n2 = load("norm2", H);
    float *x = (float*)malloc((long)SEQ*H*4);
    FILE *f = fopen("build/h3_final_x0.bin", "rb");
    if (!f || fread(x, 4, (size_t)SEQ*H, f) != (size_t)SEQ*H) { fprintf(stderr, "ERR x0\n"); return 1; }
    fclose(f);
    float *temb = (float*)malloc(TE*4);
    for (int i = 0; i < TE; i++) temb[i] = sinf(1.0f * powf(10000.0f, -(float)i/(float)TE));
    int idx[SEQ] = {0,0,0,0};
    float *rc = (float*)malloc((size_t)SEQ*ROT*4), *rs = (float*)calloc((size_t)SEQ*ROT, 4);
    for (long i = 0; i < (long)SEQ*ROT; i++) rc[i] = 1.0f; /* identity rotary */
    float *scratch = (float*)malloc(((size_t)SEQ*INNER*4 + (size_t)HEADS*SEQ*SEQ) * 4);

    wubumm_h3block_t *b = wubumm_h3block_init(H, HEADS, HD, FFN, TE,
        to_q,to_k,to_v,to_out,nq,nk,ff1,ff2,ffg,aw,ab,n1,n2);
    if (!b) { fprintf(stderr, "init failed\n"); return 1; }
    wubumm_h3block_forward(b, x, temb, idx, rc, rs, SEQ, ROT, scratch);
    f = fopen("build/h3_dense_b0.bin", "wb");
    fwrite(x, 4, (size_t)SEQ*H, f); fclose(f);
    double rms = 0; for (long i = 0; i < (long)SEQ*H; i++) rms += (double)x[i]*x[i];
    printf("DENSE_B0 rms=%.6f -> build/h3_dense_b0.bin\n", sqrt(rms/((double)SEQ*H)));
    wubumm_h3block_close(b);
    return 0;
}
