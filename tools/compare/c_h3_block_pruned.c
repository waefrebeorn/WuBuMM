/* c_h3_block_pruned.c — Test H3 block with pruned model weights (te_dim=8).
 * Build: gcc -O2 -I src c_h3_block_pruned.c src/wubumm_h3block.c src/wubumm_matmul.c src/wubumm_rmsnorm.c src/wubumm_folded.c src/wubumm_nf4.c -o c_h3_block_pruned.exe -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_h3block.h"

#define SEC "build/h3ref/"

static float *load_f(const char *name, size_t count) {
    char path[256]; snprintf(path, sizeof(path), "%s%s.bin", SEC, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t n = sz / sizeof(float);
    if (n != count) fprintf(stderr, "WARN: %s expected %zu got %zu\n", path, count, n);
    float *p = (float*)malloc(sz);
    fread(p, 1, sz, f); fclose(f);
    return p;
}

static int *load_i(const char *name, size_t count) {
    char path[256]; snprintf(path, sizeof(path), "%s%s.bin", SEC, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); return NULL; }
    int *p = (int*)malloc(count * sizeof(int));
    fread(p, sizeof(int), count, f); fclose(f);
    return p;
}

static float cosine(const float *a, const float *b, size_t n) {
    double da = 0, db = 0, dot = 0;
    for (size_t i = 0; i < n; i++) { dot += (double)a[i]*b[i]; da += (double)a[i]*a[i]; db += (double)b[i]*b[i]; }
    return (float)(dot / (sqrt(da)*sqrt(db)+1e-12));
}

int main(void) {
    /* Pruned model: TE=8 (not 2688) */
    const int H=5376, HEADS=56, HD=128, FD=14336, TE=8;
    const int SEQ=4, MOD=3, ROPE_FREQ=16;
    const int IH=HEADS*HD, ROT_DIM=2*3*ROPE_FREQ;
    const size_t n_toq=(size_t)IH*H;

    fprintf(stderr, "Loading H3 pruned block weights (TE=%d)...\n", TE);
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
    float *y_ref   = load_f("y_py", (size_t)SEQ*H);

    if (!w_to_q||!w_to_k||!w_to_v||!w_to_out||!w_nq_w||!w_nk_w||!w_ff1||!w_ff2||!w_ffg||
        !w_ada_w||!w_ada_b||!w_n1w||!w_n2w||!w_temb||!inp_x||!inp_rc||!inp_rs||!adaln_idx) {
        fprintf(stderr, "FAIL: load error\n"); return 1;
    }
    fprintf(stderr, "All loaded. H=%d HEADS=%d FD=%d TE=%d SEQ=%d\n", H, HEADS, FD, TE, SEQ);

    wubumm_h3block_t *blk = wubumm_h3block_init(H, HEADS, HD, FD, TE,
        w_to_q, w_to_k, w_to_v, w_to_out,
        w_nq_w, w_nk_w, w_ff1, w_ff2, w_ffg,
        w_ada_w, w_ada_b, w_n1w, w_n2w);
    if (!blk) { fprintf(stderr, "FAIL: init\n"); return 1; }

    float *out = (float*)malloc((size_t)SEQ*H*sizeof(float));
    memcpy(out, inp_x, (size_t)SEQ*H*sizeof(float));
    size_t scratch_sz = (size_t)SEQ*IH*4 + (size_t)HEADS*SEQ*SEQ;
    float *scratch = (float*)malloc(scratch_sz*sizeof(float));

    fprintf(stderr, "Running C forward...\n");
    wubumm_h3block_forward(blk, out, w_temb, adaln_idx, inp_rc, inp_rs, SEQ, ROT_DIM, scratch);

    /* Compare with Python reference */
    if (y_ref) {
        float cos = cosine(out, y_ref, (size_t)SEQ*H);
        float maxdiff = 0;
        for (int i = 0; i < SEQ*H; i++) {
            float d = fabsf(out[i] - y_ref[i]);
            if (d > maxdiff) maxdiff = d;
        }
        fprintf(stderr, "\n=== H3 Pruned Block Parity ===\n");
        fprintf(stderr, "cosine = %.6f\n", cos);
        fprintf(stderr, "maxdiff = %.6f\n", maxdiff);
        fprintf(stderr, "C   first 8: %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
            out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]);
        fprintf(stderr, "Py  first 8: %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
            y_ref[0], y_ref[1], y_ref[2], y_ref[3], y_ref[4], y_ref[5], y_ref[6], y_ref[7]);
        if (cos > 0.99f) fprintf(stderr, "=== PASS (cosine > 0.99) ===\n");
        else fprintf(stderr, "=== NEEDS WORK (cosine < 0.99) ===\n");
    } else {
        fprintf(stderr, "No Python reference found. C output:\n");
        fprintf(stderr, "first 8: %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
            out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]);
    }

    free(out); free(scratch);
    wubumm_h3block_close(blk);
    return 0;
}
