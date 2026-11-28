/* test_text_refine.c — run the H3 token refiner standalone and report stats. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "wubumm_h3_text.h"
#include "wubumm_safetensors.h"

int main(int argc, char **argv) {
    const char *ckpt = argc > 1 ? argv[1]
        : "C:/AI_NVMe/pi3/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors";
    const char *rawp = argc > 2 ? argv[2] : "build/text_embeds_raw.bin";
    const int TD = 5120, HID = 5376, HEADS = 56, HD = 128, FFN = 14336;
    /* Derive the token count from the file. This was hardcoded to 100 while the real embedding
     * file holds 76 tokens, so the last 24 rows of every dump were uninitialised malloc memory -
     * a dump that looks plausible and is a quarter garbage. */
    int T = 0;

    FILE *f = fopen(rawp, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", rawp); return 1; }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    T = (int)(fsz / ((long)TD * (long)sizeof(float)));
    fprintf(stderr, "raw file %ld bytes -> %d tokens x %d\n", fsz, T, TD);
    if (T <= 0) { fprintf(stderr, "empty embedding file\n"); return 1; }
    float *raw = malloc((size_t)T * TD * sizeof(float));
    size_t got = fread(raw, sizeof(float), (size_t)T * TD, f);
    fclose(f);
    fprintf(stderr, "raw: read %zu floats\n", got);
    double ss = 0; for (size_t i = 0; i < (size_t)T * TD; i++) ss += (double)raw[i] * raw[i];
    fprintf(stderr, "raw rms %.4f\n", sqrt(ss / ((double)T * TD)));

    wubumm_st_t *st = wubumm_st_open(ckpt);
    if (!st) { fprintf(stderr, "cannot open ckpt\n"); return 1; }

    float *out = wubumm_h3_text_refine(st, raw, T, TD, HID, HEADS, HD, FFN, 1e-5f);
    if (!out) { fprintf(stderr, "refine FAILED\n"); return 2; }
    ss = 0; float mn = 1e30f, mx = -1e30f;
    for (size_t i = 0; i < (size_t)T * HID; i++) {
        ss += (double)out[i] * out[i];
        if (out[i] < mn) mn = out[i];
        if (out[i] > mx) mx = out[i];
    }
    fprintf(stderr, "refined: rms %.4f range [%.4f, %.4f]\n", sqrt(ss / ((double)T * HID)), mn, mx);
    FILE *o = fopen("build/text_refined.bin", "wb");
    int dims[2] = {T, HID};
    fwrite(dims, sizeof(int), 2, o);
    fwrite(out, sizeof(float), (size_t)T * HID, o);
    fclose(o);
    fprintf(stderr, "wrote build/text_refined.bin [%d,%d]\n", T, HID);
    free(out); free(raw);
    wubumm_st_close(st);
    return 0;
}
