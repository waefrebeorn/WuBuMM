/* Test condition encoder against Python reference */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "wubumm_cond_enc.h"

int main() {
    /* Load Python reference output */
    FILE *f = fopen("D:/WuBuMM_build/reference_outputs/long_04_condition.bin", "rb");
    if (!f) { printf("FAIL: open ref\n"); return 1; }
    fseek(f, 0, SEEK_END);
    long ref_bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    float *ref = (float*)malloc(ref_bytes);
    fread(ref, sizeof(float), ref_bytes / sizeof(float), f);
    fclose(f);
    
    /* Get shape */
    FILE *sf = fopen("D:/WuBuMM_build/reference_outputs/long_04_condition.shape", "r");
    int dims[3], n_dims = 0;
    char shape_str[256];
    fgets(shape_str, sizeof(shape_str), sf);
    fclose(sf);
    /* Parse comma-separated dims */
    char *tok = strtok(shape_str, ",");
    while (tok && n_dims < 3) {
        dims[n_dims++] = atoi(tok);
        tok = strtok(NULL, ",");
    }
    /* dims = [batch=1, latent_frames, 2048] */
    int ref_latent_frames = dims[1];
    int ref_dim = dims[2];
    printf("Python ref: %d latent frames x %d dims\n", ref_latent_frames, ref_dim);
    
    /* Load frame hiddens */
    FILE *hf = fopen("D:/WuBuMM_build/reference_outputs/long_03_frame_hiddens.bin", "rb");
    if (!hf) { printf("FAIL: open hiddens\n"); return 1; }
    fseek(hf, 0, SEEK_END);
    long hid_bytes = ftell(hf);
    fseek(hf, 0, SEEK_SET);
    float *hid = (float*)malloc(hid_bytes);
    fread(hid, sizeof(float), hid_bytes / sizeof(float), hf);
    fclose(hf);
    
    FILE *hsf = fopen("D:/WuBuMM_build/reference_outputs/long_03_frame_hiddens.shape", "r");
    fgets(shape_str, sizeof(shape_str), hsf);
    fclose(hsf);
    n_dims = 0;
    tok = strtok(shape_str, ",");
    while (tok && n_dims < 3) {
        dims[n_dims++] = atoi(tok);
        tok = strtok(NULL, ",");
    }
    /* dims = [batch=1, frames, 32768] */
    int n_frames = dims[1];
    int hid_dim = dims[2];
    printf("Frame hiddens: %d frames x %d dims\n", n_frames, hid_dim);
    
    /* Create condition encoder */
    wubumm_cond_enc_t *enc = wubumm_cond_enc_create("D:/WuBuMM_build/reference_outputs/condition_encoder");
    if (!enc) { printf("FAIL: create enc\n"); return 1; }
    
    /* Run forward */
    int latent_length = wubumm_cond_enc_latent_length(n_frames);
    printf("C latent length: %d (vs Python %d)\n", latent_length, ref_latent_frames);
    
    float *out = (float*)malloc(latent_length * 2048 * sizeof(float));
    wubumm_cond_enc_forward(enc, hid, out, n_frames);
    
    /* Compare */
    float max_err = 0, sum_err = 0;
    int n_compare = ref_latent_frames * 2048;
    if (latent_length * 2048 < n_compare) n_compare = latent_length * 2048;
    
    for (int i = 0; i < n_compare; i++) {
        float err = fabsf(out[i] - ref[i]);
        if (err > max_err) max_err = err;
        sum_err += err;
    }
    float avg_err = sum_err / n_compare;
    printf("Max error: %e\n", max_err);
    printf("Avg error: %e\n", avg_err);
    
    if (max_err < 0.1f) {
        printf("PASS: Condition encoder matches Python!\n");
    } else {
        printf("FAIL: Max error too large\n");
        /* Print first few values */
        for (int i = 0; i < 10; i++) {
            printf("  [%d] C=%f Python=%f diff=%e\n", i, out[i], ref[i], fabsf(out[i]-ref[i]));
        }
    }
    
    free(ref); free(hid); free(out);
    wubumm_cond_enc_destroy(enc);
    return 0;
}
