/* h3_full_model_test.c — Load ALL 50 blocks from Kijai model, run full forward.
 * This is the real test: does our C11 engine match Wan2GP's output?
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dirent.h>
#include "wubumm_h3block.h"

#define H 5376
#define HEADS 56
#define HD 128
#define FD 14336
#define TE 8
#define IH (HEADS * HD)
#define MOD 3
#define LAYERS 50
#define SEQ 4

static float* load_bin(const char *path, size_t expected) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    float *buf = (float*)malloc(sz);
    if (!buf) { fclose(f); return NULL; }
    fread(buf, 1, sz, f);
    fclose(f);
    size_t got = sz / sizeof(float);
    if (got != expected) fprintf(stderr, "WARN %s: expected %zu got %zu\n", path, expected, got);
    return buf;
}

static int* load_bin_i(const char *path, size_t expected) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    int *buf = (int*)malloc(sz);
    if (!buf) { fclose(f); return NULL; }
    fread(buf, 1, sz, f);
    fclose(f);
    return buf;
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "build/h3_test_block";
    char path[1024];
    
    printf("Loading H3 model from %s...\n", dir);
    
    /* Load all 50 blocks — note: needs ~30GB RAM for F32 weights */
    /* For testing with limited RAM, reduce LAYERS */
    int max_layers = LAYERS;
    /* Check available memory — if < 32GB, only load 10 blocks */
    wubumm_h3block_t *blocks[LAYERS];
    int loaded = 0;
    
    for (int bl = 0; bl < LAYERS; bl++) {
        snprintf(path, sizeof path, "%s/block_%d_to_q.bin", dir, bl);
        float *to_q = load_bin(path, (size_t)IH * H);
        snprintf(path, sizeof path, "%s/block_%d_to_k.bin", dir, bl);
        float *to_k = load_bin(path, (size_t)IH * H);
        snprintf(path, sizeof path, "%s/block_%d_to_v.bin", dir, bl);
        float *to_v = load_bin(path, (size_t)IH * H);
        snprintf(path, sizeof path, "%s/block_%d_to_out.bin", dir, bl);
        float *to_out = load_bin(path, (size_t)H * IH);
        snprintf(path, sizeof path, "%s/block_%d_nq_w.bin", dir, bl);
        float *nq_w = load_bin(path, HD);
        snprintf(path, sizeof path, "%s/block_%d_nk_w.bin", dir, bl);
        float *nk_w = load_bin(path, HD);
        snprintf(path, sizeof path, "%s/block_%d_ff1.bin", dir, bl);
        float *ff1 = load_bin(path, (size_t)FD * H);
        snprintf(path, sizeof path, "%s/block_%d_ff2.bin", dir, bl);
        float *ff2 = load_bin(path, (size_t)H * FD);
        snprintf(path, sizeof path, "%s/block_%d_ffg.bin", dir, bl);
        float *ffg = load_bin(path, (size_t)FD * H);
        snprintf(path, sizeof path, "%s/block_%d_adaln_w.bin", dir, bl);
        float *ada_w = load_bin(path, (size_t)6*MOD*H*TE);
        snprintf(path, sizeof path, "%s/block_%d_adaln_b.bin", dir, bl);
        float *ada_b = load_bin(path, (size_t)6*MOD*H);
        snprintf(path, sizeof path, "%s/block_%d_norm1_w.bin", dir, bl);
        float *n1w = load_bin(path, H);
        snprintf(path, sizeof path, "%s/block_%d_norm2_w.bin", dir, bl);
        float *n2w = load_bin(path, H);
        
        if (!to_q) {
            fprintf(stderr, "Block %d: file not found, stopping\n", bl);
            break;
        }
        
        blocks[bl] = wubumm_h3block_init(H, HEADS, HD, FD, TE,
            to_q, to_k, to_v, to_out, nq_w, nk_w, ff1, ff2, ffg, ada_w, ada_b, n1w, n2w);
        
        if (!blocks[bl]) {
            fprintf(stderr, "Block %d: init failed\n", bl);
            break;
        }
        loaded++;
    }
    
    printf("Loaded %d/%d blocks\n", loaded, LAYERS);
    
    if (loaded < LAYERS) {
        printf("Not all blocks available. Need to run h3_load_weights.py first.\n");
        return 1;
    }
    
    /* Load test inputs */
    snprintf(path, sizeof path, "%s/inp_x.bin", dir);
    float *inp_x = load_bin(path, (size_t)SEQ * H);
    snprintf(path, sizeof path, "%s/w_temb.bin", dir);
    float *temb = load_bin(path, TE);
    snprintf(path, sizeof path, "%s/inp_rot_cos.bin", dir);
    float *rot_cos = load_bin(path, (size_t)SEQ * 96);
    snprintf(path, sizeof path, "%s/inp_rot_sin.bin", dir);
    float *rot_sin = load_bin(path, (size_t)SEQ * 96);
    
    if (!inp_x || !temb || !rot_cos || !rot_sin) {
        fprintf(stderr, "Missing test inputs\n");
        return 1;
    }
    
    /* Run all 50 blocks */
    float *x = (float*)malloc((size_t)SEQ * H * sizeof(float));
    memcpy(x, inp_x, (size_t)SEQ * H * sizeof(float));
    
    size_t scratch_sz = (size_t)SEQ * IH * 4 + (size_t)HEADS * SEQ * SEQ;
    float *scratch = (float*)malloc(scratch_sz * sizeof(float));
    
    printf("Running %d blocks...\n", LAYERS);
    int *adaln_idx = (int*)calloc(SEQ, sizeof(int));  /* all zeros = video tokens */
    
    for (int bl = 0; bl < LAYERS; bl++) {
        wubumm_h3block_forward(blocks[bl], x, temb, adaln_idx, rot_cos, rot_sin, SEQ, 96, scratch);
        if (bl % 10 == 0) printf("  Block %d done\n", bl);
    }
    
    printf("Done. First 8 values: ");
    for (int i = 0; i < 8; i++) printf("%.4f ", x[i]);
    printf("\n");
    
    /* Save output */
    FILE *f = fopen("build/h3_full_output.bin", "wb");
    fwrite(x, sizeof(float), (size_t)SEQ * H, f);
    fclose(f);
    printf("Output saved to build/h3_full_output.bin\n");
    
    free(x); free(scratch); free(adaln_idx);
    for (int i = 0; i < loaded; i++) wubumm_h3block_close(blocks[i]);
    return 0;
}
