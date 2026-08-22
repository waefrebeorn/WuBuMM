/* c_h3_load_and_run2.c — WuBuMM H3 block: load individual .bin files, run engine, dump output.
 * Build: gcc -O2 -I src c_h3_load_and_run2.c src/wubumm_h3block.c src/wubumm_matmul.c src/wubumm_nf4.c -o c_h3_load_and_run.exe -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_h3block.h"

#define SEC "build/"

static float *load_f(const char *name, size_t count) {
    char path[256]; snprintf(path, sizeof(path), "%s%s.bin", SEC, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); return NULL; }
    float *p = (float*)malloc(count * sizeof(float));
    if (!p) { fclose(f); return NULL; }
    if (fread(p, sizeof(float), count, f) != count) {
        fprintf(stderr, "FAIL: short read %s (%zu)\n", path, count); free(p); return NULL;
    }
    fclose(f);
    return p;
}

static int *load_i(const char *name, size_t count) {
    char path[256]; snprintf(path, sizeof(path), "%s%s.bin", SEC, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); return NULL; }
    int *p = (int*)malloc(count * sizeof(int));
    if (!p) { fclose(f); return NULL; }
    if (fread(p, sizeof(int), count, f) != count) {
        fprintf(stderr, "FAIL: short read %s (%zu)\n", path, count); free(p); return NULL;
    }
    fclose(f);
    return p;
}

int main(void) {
    const int H=5376, HEADS=56, HD=128, FD=14336, TE=2688;
    const int SEQ=4, MOD=3, ROPE_FREQ=16;
    const int IH=HEADS*HD, ROT_DIM=2*3*ROPE_FREQ;
    const size_t n_toq=(size_t)IH*H;

    fprintf(stderr, "Loading H3 weights...\n");
    float *w_to_q  = load_f("w_to_q", n_toq);
    float *w_to_k  = load_f("w_to_k", n_toq);
    float *w_to_v  = load_f("w_to_v", n_toq);
    float *w_to_out = load_f("w_to_out", (size_t)H*IH);
    float *w_nq_w  = load_f("w_nq_w", HD);
    float *w_nk_w  = load_f("w_nk_w", HD);
    float *w_ff1   = load_f("w_ff1", (size_t)FD*H);
    float *w_ff2   = load_f("w_ff2", (size_t)H*FD);
    float *w_ffg   = load_f("w_ffg", (size_t)FD*H);
    float *w_ada_w = load_f("w_ada_w", (size_t)6*MOD*H*TE);
    float *w_ada_b = load_f("w_ada_b", (size_t)6*MOD*H);
    float *w_n1w   = load_f("w_n1w", H);
    float *w_n2w   = load_f("w_n2w", H);
    float *w_temb  = load_f("w_temb", TE);
    float *inp_x   = load_f("inp_x", (size_t)SEQ*H);
    float *inp_rc  = load_f("inp_rot_cos", (size_t)SEQ*ROT_DIM);
    float *inp_rs  = load_f("inp_rot_sin", (size_t)SEQ*ROT_DIM);
    int *adaln_idx = load_i("inp_adaln_idx", SEQ);

    if (!w_to_q||!w_to_k||!w_to_v||!w_to_out||!w_nq_w||!w_nk_w||!w_ff1||!w_ff2||!w_ffg||
        !w_ada_w||!w_ada_b||!w_n1w||!w_n2w||!w_temb||!inp_x||!inp_rc||!inp_rs||!adaln_idx) {
        fprintf(stderr, "FAIL: load error\n"); return 1;
    }
    fprintf(stderr, "All loaded. H=%d HEADS=%d FD=%d SEQ=%d\n", H, HEADS, FD, SEQ);

    wubumm_h3block_t *blk = wubumm_h3block_init(H, HEADS, HD, FD, TE,
        w_to_q, w_to_k, w_to_v, w_to_out,
        w_nq_w, w_nk_w, w_ff1, w_ff2, w_ffg,
        w_ada_w, w_ada_b, w_n1w, w_n2w);
    if (!blk) { fprintf(stderr, "FAIL: init\n"); return 1; }

    float *out = (float*)malloc((size_t)SEQ*H*sizeof(float));
    memcpy(out, inp_x, (size_t)SEQ*H*sizeof(float));
    size_t scratch_sz = (size_t)SEQ*IH*4 + (size_t)HEADS*SEQ*SEQ;
    float *scratch = (float*)malloc(scratch_sz*sizeof(float));

    wubumm_h3block_forward(blk, out, w_temb, adaln_idx, inp_rc, inp_rs, SEQ, ROT_DIM, scratch);
    wubumm_h3block_close(blk);

    double ss=0; for(long i=0;i<(size_t)SEQ*H;i++) ss+=(double)out[i]*out[i];
    fprintf(stderr, "Engine rms=%.4f\n", sqrtf((float)(ss/((size_t)SEQ*H))));

    FILE *fo=fopen("build/h3_eng.bin","wb");
    if(fo){ fwrite(out,sizeof(float),(size_t)SEQ*H,fo); fclose(fo); }
    fprintf(stderr, "Dumped build/h3_eng.bin\n");

    free(w_to_q); free(w_to_k); free(w_to_v); free(w_to_out);
    free(w_nq_w); free(w_nk_w); free(w_ff1); free(w_ff2); free(w_ffg);
    free(w_ada_w); free(w_ada_b); free(w_n1w); free(w_n2w); free(w_temb);
    free(inp_x); free(inp_rc); free(inp_rs); free(adaln_idx);
    free(out); free(scratch);
    return 0;
}
