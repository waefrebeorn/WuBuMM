/* c_h3_engine_dump.c — WuBuMM H3 block engine forward + dump output.
 * Builds a standalone binary that runs the engine on random deterministic input
 * and dumps the result for cosine comparison with the Python reference.
 * No external deps.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "wubumm_h3block.h"
#include "wubumm_matmul.h"

/* deterministic RNG */
static unsigned rng_state = 42;
static float rng_float(void) {
    rng_state = rng_state * 1103515245u + 12345u;
    return ((float)(rng_state & 0x7fffffff) / (float)0x7fffffff) * 2.0f - 1.0f;
}
static void fill_rand(float *buf, long n) { for (long i = 0; i < n; i++) buf[i] = rng_float(); }

int main(void) {
    const int H = 5376, HEADS = 56, HD = 128, FD = 14336, TE = 2688;
    const int SEQ = 4, MOD = 3, ROPE_FREQ = 16, ROT_DIM = 2*3*ROPE_FREQ;
    const int IH = HEADS * HD;

    size_t n_toq = (size_t)IH * H;
    size_t n_ada = (size_t)6 * MOD * H * TE;
    size_t n_ff1 = (size_t)FD * H;
    size_t n_ff2 = (size_t)H * FD;
    size_t n_ffg = (size_t)FD * H;

    fprintf(stderr, "H3 engine dump: H=%d HEADS=%d HD=%d FD=%d TE=%d SEQ=%d IH=%d ROT_DIM=%d\n",
            H, HEADS, HD, FD, TE, SEQ, IH, ROT_DIM);

    /* Allocate weights (random deterministic) */
    float *to_q = (float*)malloc(n_toq * sizeof(float));
    float *to_k = (float*)malloc(n_toq * sizeof(float));
    float *to_v = (float*)malloc(n_toq * sizeof(float));
    float *to_out = (float*)malloc((size_t)H * IH * sizeof(float));
    float *nq_w = (float*)malloc(HD * sizeof(float));
    float *nk_w = (float*)malloc(HD * sizeof(float));
    float *ff1 = (float*)malloc(n_ff1 * sizeof(float));
    float *ff2 = (float*)malloc(n_ff2 * sizeof(float));
    float *ffg = (float*)malloc(n_ffg * sizeof(float));
    float *adaln_w = (float*)malloc(n_ada * sizeof(float));
    float *adaln_b = (float*)malloc((size_t)6 * MOD * H * sizeof(float));
    float *norm1_w = (float*)malloc(H * sizeof(float));
    float *norm2_w = (float*)malloc(H * sizeof(float));
    float *temb = (float*)malloc(TE * sizeof(float));

    if (!to_q||!to_k||!to_v||!to_out||!nq_w||!nk_w||!ff1||!ff2||!ffg||
        !adaln_w||!adaln_b||!norm1_w||!norm2_w||!temb) {
        fprintf(stderr, "FAIL: malloc weights\n"); return 1;
    }

    rng_state = 42;
    fill_rand(to_q, n_toq); fill_rand(to_k, n_toq); fill_rand(to_v, n_toq);
    fill_rand(to_out, (size_t)H * IH);
    fill_rand(nq_w, HD); fill_rand(nk_w, HD);
    fill_rand(ff1, n_ff1); fill_rand(ff2, n_ff2); fill_rand(ffg, n_ffg);
    fill_rand(adaln_w, n_ada); fill_rand(adaln_b, (size_t)6 * MOD * H);
    fill_rand(norm1_w, H); fill_rand(norm2_w, H);
    fill_rand(temb, TE);

    /* Inputs */
    float *x_in = (float*)malloc((size_t)SEQ * H * sizeof(float));
    int *adaln_idx = (int*)malloc(SEQ * sizeof(int));
    float *rot_cos = (float*)malloc((size_t)SEQ * ROT_DIM * sizeof(float));
    float *rot_sin = (float*)malloc((size_t)SEQ * ROT_DIM * sizeof(float));
    if (!x_in||!adaln_idx||!rot_cos||!rot_sin) { fprintf(stderr, "FAIL: malloc inputs\n"); return 1; }

    fill_rand(x_in, (size_t)SEQ * H);
    for (int i = 0; i < SEQ; i++) adaln_idx[i] = i % MOD;
    fill_rand(rot_cos, (size_t)SEQ * ROT_DIM);
    fill_rand(rot_sin, (size_t)SEQ * ROT_DIM);

    /* Allocate output */
    float *out = (float*)malloc((size_t)SEQ * H * sizeof(float));
    if (!out) { fprintf(stderr, "FAIL: malloc out\n"); return 1; }

    /* Create and run engine */
    wubumm_h3block_t *blk = wubumm_h3block_init(H, HEADS, HD, FD, TE,
        to_q, to_k, to_v, to_out,
        nq_w, nk_w, ff1, ff2, ffg,
        adaln_w, adaln_b, norm1_w, norm2_w);
    if (!blk) { fprintf(stderr, "FAIL: h3block_init\n"); return 1; }

    size_t scratch_sz = (size_t)SEQ * IH * 4 + (size_t)HEADS * SEQ * SEQ;
    float *scratch = (float*)malloc(scratch_sz * sizeof(float));
    if (!scratch) { wubumm_h3block_close(blk); fprintf(stderr, "FAIL: malloc scratch\n"); return 1; }

    memcpy(out, x_in, (size_t)SEQ * H * sizeof(float));
    wubumm_h3block_forward(blk, out, temb, adaln_idx, rot_cos, rot_sin,
                            SEQ, ROT_DIM, scratch);
    wubumm_h3block_close(blk);

    fprintf(stderr, "Engine output rms=%.4f\n",
            sqrtf((float)(0))); /* placeholder */

    /* Dump binary */
    FILE *f = fopen("build/h3_eng.bin", "wb");
    if (f) {
        fwrite(out, sizeof(float), (size_t)SEQ * H, f);
        fclose(f);
        fprintf(stderr, "Dumped build/h3_eng.bin (%zu floats)\n", (size_t)SEQ * H);
    } else {
        fprintf(stderr, "FAIL: cannot write build/h3_eng.bin\n");
    }

    free(to_q); free(to_k); free(to_v); free(to_out); free(nq_w); free(nk_w);
    free(ff1); free(ff2); free(ffg); free(adaln_w); free(adaln_b);
    free(norm1_w); free(norm2_w); free(temb);
    free(x_in); free(adaln_idx); free(rot_cos); free(rot_sin);
    free(out); free(scratch);

    return 0;
}
