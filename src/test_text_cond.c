/* test_text_cond.c — test text conditioning pipeline */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "h3_text_conditioning.h"

#define TEXT_DIM 5120
#define H 5376



int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <safetensors>\n", argv[0]); return 1; }
    
    wubumm_st_t *st = wubumm_st_open(argv[1]);
    if (!st) { fprintf(stderr, "FAIL: cannot open %s\n", argv[1]); return 1; }
    
    fprintf(stderr, "Loading text conditioner...\n");
    TextConditioner tc;
    if (h3tc_init(&tc, st) != 0) {
        fprintf(stderr, "FAIL: h3tc_init\n");
        wubumm_st_close(st);
        return 1;
    }
    
    /* Create dummy text embeddings [4, TEXT_DIM] */
    int text_len = 4;
    float *text_emb = (float *)calloc((size_t)text_len * TEXT_DIM, sizeof(float));
    for (int i = 0; i < text_len * TEXT_DIM; i++)
        text_emb[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
    
    /* Apply condition_proj */
    float *cond_out = (float *)calloc((size_t)text_len * H, sizeof(float));
    h3tc_cond_proj(&tc, cond_out, text_emb, text_len);
    
    /* Check condition_proj output */
    float cmin = 1e30f, cmax = -1e30f, cmean = 0.0f;
    for (int i = 0; i < text_len * H; i++) {
        if (cond_out[i] < cmin) cmin = cond_out[i];
        if (cond_out[i] > cmax) cmax = cond_out[i];
        cmean += cond_out[i];
    }
    cmean /= (text_len * H);
    fprintf(stderr, "condition_proj output: range=[%.4f, %.4f] mean=%.6f\n", cmin, cmax, cmean);
    
    /* Apply token_refiner */
    h3tc_refine(&tc, cond_out, text_len);
    
    /* Check refiner output */
    float rmin = 1e30f, rmax = -1e30f, rmean = 0.0f;
    for (int i = 0; i < text_len * H; i++) {
        if (cond_out[i] < rmin) rmin = cond_out[i];
        if (cond_out[i] > rmax) rmax = cond_out[i];
        rmean += cond_out[i];
    }
    rmean /= (text_len * H);
    fprintf(stderr, "token_refiner output: range=[%.4f, %.4f] mean=%.6f\n", rmin, rmax, rmean);
    
    /* Check for NaN */
    int nan_count = 0;
    for (int i = 0; i < text_len * H; i++)
        if (isnan(cond_out[i]) || isinf(cond_out[i])) nan_count++;
    fprintf(stderr, "NaN/Inf count: %d / %d\n", nan_count, text_len * H);
    
    if (nan_count == 0 && rmax - rmin > 0.001f) {
        fprintf(stderr, "PASS: text conditioning works!\n");
    } else {
        fprintf(stderr, "FAIL: output is degenerate\n");
    }
    
    free(text_emb); free(cond_out);
    h3tc_free(&tc);
    wubumm_st_close(st);
    return (nan_count == 0 && rmax - rmin > 0.001f) ? 0 : 1;
}
