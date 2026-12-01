/*
 * tools/export_h3_int8.c — repack an INT8 H3 checkpoint into the per-layer files that the
 * mmap/INT8 engine path expects.
 *
 * WHY THIS EXISTS
 *   h3vk2_safetensors_v2.c dequantises every block's weights on the CPU (convrot unrotation) and
 *   uploads f16 -- measured at ~535 ms per block, 29.8 s of a 31.0 s two-step take. h3vk2_i8.c
 *   instead mmaps per-layer INT8 files and uploads packed INT8 + per-row scales once per block, so
 *   shader 27 (SHADER_GEMM_I8) does the dequantisation on the GPU. That halves PCIe traffic and
 *   removes the CPU dequant entirely -- but nothing ever produced the files it wants
 *   (build/h3_q8_weights was empty).
 *
 * WHY IT IS A BYTE COPY, NOT A REQUANTISATION
 *   The checkpoint already stores weights as INT8 packed four-per-uint32 with a per-row float
 *   scale. The target format wants exactly those bytes, split per matrix. So this tool copies and
 *   slices raw bytes: the exported values are bit-identical to the checkpoint, with no second
 *   quantisation step and therefore no quality question to answer.
 *
 * TARGET FORMAT (read out of h3vk2_i8.c, not assumed)
 *   block_<n>_q.i8   / .scale   rows IH   (from fused qkv rows 0..IH)
 *   block_<n>_k.i8   / .scale   rows IH   (qkv rows IH..2IH)
 *   block_<n>_v.i8   / .scale   rows IH   (qkv rows 2IH..3IH)
 *   block_<n>_out.i8 / .scale   rows H
 *   block_<n>_ffg.i8 / .scale   rows FD  (fc1 gate rows 0..FD)
 *   block_<n>_ff1.i8 / .scale   rows FD  (fc1 up rows FD..2FD)
 *   block_<n>_ff2.i8 / .scale   rows H   (fc2)
 *   Each row is H (or IH/FD) int8 values = cols/4 uint32 words, so row slicing is 4-byte aligned.
 *
 * USAGE
 *   export_h3_int8 <checkpoint.safetensors> <outdir> [--list] [--block N] [--layers 50]
 *
 *   --list      print every tensor name/dtype/shape and exit (use this to confirm names)
 *   --block N   export one block only (fast format check before a full ~19 GB export)
 *
 * Build: gcc -std=c11 -O2 tools/export_h3_int8.c src/wubumm_st.c -o build/export_h3_int8.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "wubumm_st.h"

#define H_DEF   5376
#define IH_DEF  7168
#define FD_DEF  14336

static int64_t H = H_DEF, IH = IH_DEF, FD = FD_DEF;

/* Write raw bytes to a file. Returns 0 on success. */
static int write_bytes(const char *path, const void *data, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "FAIL open %s\n", path); return -1; }
    size_t w = fwrite(data, 1, n, f);
    fclose(f);
    if (w != n) { fprintf(stderr, "FAIL write %s (%zu of %zu)\n", path, w, n); return -1; }
    return 0;
}

/* Copy rows [row0, row0+nrows) of an INT8-packed matrix, rows are cols bytes each. */
static int emit_slice(wst_ctx_t *ctx, const wst_tensor_t *w, int64_t row0, int64_t nrows,
                      int64_t cols, const char *outdir, int block, const char *label)
{
    char path[512];
    const uint8_t *base = (const uint8_t *)wst_tensor_raw(ctx, w);
    if (!base) { fprintf(stderr, "FAIL raw %s\n", label); return -1; }
    size_t row_bytes = (size_t)(cols);
    const uint8_t *src = base + (size_t)row0 * row_bytes;
    snprintf(path, sizeof path, "%s/block_%d_%s.i8", outdir, block, label);
    if (write_bytes(path, src, (size_t)nrows * row_bytes) != 0) return -1;
    return 0;
}

/* Copy a float32 scale vector (or a slice of one). */
static int emit_scale(wst_ctx_t *ctx, const wst_tensor_t *s, int64_t off, int64_t n,
                      const char *outdir, int block, const char *label)
{
    char path[512];
    /* Allocate for the tensor's FULL element count, not the slice length: wst_read_tensor_f32
     * writes n_elements floats, and the fused qkv scale tensor holds 3*IH = 21504 values even when
     * we only want one IH-sized slice of it. Sizing to the slice overflowed the heap (segfault
     * after q/k/v had already been written). */
    size_t total = (size_t)(s->n_elements ? s->n_elements : (uint64_t)n);
    float *tmp = (float *)malloc(total * sizeof(float));
    if (!tmp) return -1;
    /* wst_read_tensor_f32 returns 1 on success (odd polarity documented in wst.h), so the failure
     * test must be a negation. */
    if (!wst_read_tensor_f32(ctx, s, tmp)) { free(tmp); fprintf(stderr, "FAIL scale read %s\n", label); return -1; }
    snprintf(path, sizeof path, "%s/block_%d_%s.scale", outdir, block, label);
    int rc = write_bytes(path, tmp + off, (size_t)n * sizeof(float));
    free(tmp);
    return rc;
}

static const wst_tensor_t *need(wst_ctx_t *ctx, char *buf, size_t bufsz, const char *fmt,
                                int block, const char *what)
{
    snprintf(buf, bufsz, fmt, block);
    const wst_tensor_t *t = wst_find_tensor(ctx, buf);
    if (!t) fprintf(stderr, "MISSING %s (looked for '%s')\n", what, buf);
    return t;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s <checkpoint.safetensors> <outdir> [--list] [--block N] [--layers N]\n", argv[0]);
        return 2;
    }
    const char *ckpt = argv[1];
    const char *outdir = argv[2];
    int do_list = 0, only_block = -1, layers = 50;

    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--list")) do_list = 1;
        else if (!strcmp(argv[i], "--block") && i + 1 < argc) only_block = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) layers = atoi(argv[++i]);
    }

    wst_ctx_t *ctx = wst_open(ckpt);
    if (!ctx) { fprintf(stderr, "FAIL open checkpoint %s\n", ckpt); return 1; }

    if (do_list) {
        int64_t n = wst_n_tensors(ctx);
        printf("tensors: %lld\n", (long long)n);
        for (int64_t i = 0; i < n; i++) {
            const wst_tensor_t *t = wst_tensor_by_index(ctx, i);
            if (!t) continue;
            /* only show block 0 plus globals, to keep the listing readable */
            if (strncmp(t->name, "blocks.", 7) == 0) {
                const char *p = t->name + 7;
                int b = atoi(p);
                if (b != 0) continue;
            }
            printf("  %-52s dtype=%d dims=%d nelem=%llu shape=[%llu,%llu]\n",
                   t->name, (int)t->dtype, t->n_dims,
                   (unsigned long long)t->n_elements,
                   (unsigned long long)(t->n_dims > 0 ? t->shape[0] : 0),
                   (unsigned long long)(t->n_dims > 1 ? t->shape[1] : 0));
        }
        wst_close(ctx);
        return 0;
    }

    int b0 = (only_block >= 0) ? only_block : 0;
    int b1 = (only_block >= 0) ? only_block : layers - 1;

    /* Infer dims from the checkpoint rather than trusting the #defines. */
    {
        char nm[256];
        const wst_tensor_t *qkv = need(ctx, nm, sizeof nm, "blocks.%d.attn.qkv_proj.weight", b0, "qkv");
        if (!qkv) { wst_close(ctx); return 1; }
        if (qkv->n_dims >= 2) { IH = (int64_t)qkv->shape[0] / 3; H = (int64_t)qkv->shape[1]; }
        const wst_tensor_t *fc1 = need(ctx, nm, sizeof nm, "blocks.%d.mlp.fc1.weight", b0, "fc1");
        if (fc1 && fc1->n_dims >= 2) FD = (int64_t)fc1->shape[0] / 2;
        printf("inferred: H=%lld IH=%lld FD=%lld (qkv shape %llu x %llu)\n",
               (long long)H, (long long)IH, (long long)FD,
               (unsigned long long)(qkv->n_dims > 0 ? qkv->shape[0] : 0),
               (unsigned long long)(qkv->n_dims > 1 ? qkv->shape[1] : 0));
    }

    int fails = 0;
    for (int bl = b0; bl <= b1; bl++) {
        char nm[256];
        /* Tensor names carry a .weight suffix (confirmed with --list): blocks.N.attn.qkv_proj.weight */
        const wst_tensor_t *qkv = need(ctx, nm, sizeof nm, "blocks.%d.attn.qkv_proj.weight", bl, "qkv weight");
        const wst_tensor_t *qkvs = need(ctx, nm, sizeof nm, "blocks.%d.attn.qkv_proj.weight_scale", bl, "qkv scale");
        const wst_tensor_t *out = need(ctx, nm, sizeof nm, "blocks.%d.attn.out_proj.weight", bl, "out weight");
        const wst_tensor_t *outs = need(ctx, nm, sizeof nm, "blocks.%d.attn.out_proj.weight_scale", bl, "out scale");
        const wst_tensor_t *fc1 = need(ctx, nm, sizeof nm, "blocks.%d.mlp.fc1.weight", bl, "fc1 weight");
        const wst_tensor_t *fc1s = need(ctx, nm, sizeof nm, "blocks.%d.mlp.fc1.weight_scale", bl, "fc1 scale");
        const wst_tensor_t *fc2 = need(ctx, nm, sizeof nm, "blocks.%d.mlp.fc2.weight", bl, "fc2 weight");
        const wst_tensor_t *fc2s = need(ctx, nm, sizeof nm, "blocks.%d.mlp.fc2.weight_scale", bl, "fc2 scale");
        if (!qkv || !qkvs || !out || !outs || !fc1 || !fc1s || !fc2 || !fc2s) { fails++; continue; }

        /* qkv is [3*IH, H] fused; split into q,k,v each [IH, H] */
        if (emit_slice(ctx, qkv, 0,    IH, H, outdir, bl, "q")   != 0) fails++;
        if (emit_slice(ctx, qkv, IH,   IH, H, outdir, bl, "k")   != 0) fails++;
        if (emit_slice(ctx, qkv, 2*IH, IH, H, outdir, bl, "v")   != 0) fails++;
        if (emit_scale(ctx, qkvs, 0,    IH, outdir, bl, "q")     != 0) fails++;
        if (emit_scale(ctx, qkvs, IH,   IH, outdir, bl, "k")     != 0) fails++;
        if (emit_scale(ctx, qkvs, 2*IH, IH, outdir, bl, "v")     != 0) fails++;

        /* out is [H, IH] */
        if (emit_slice(ctx, out, 0, H, IH, outdir, bl, "out")    != 0) fails++;
        if (emit_scale(ctx, outs, 0, H, outdir, bl, "out")       != 0) fails++;

        /* fc1 is [2*FD, H] = gate|up */
        if (emit_slice(ctx, fc1, 0,    FD, H, outdir, bl, "ffg") != 0) fails++;
        if (emit_slice(ctx, fc1, FD,   FD, H, outdir, bl, "ff1") != 0) fails++;
        if (emit_scale(ctx, fc1s, 0,   FD, outdir, bl, "ffg")    != 0) fails++;
        if (emit_scale(ctx, fc1s, FD,  FD, outdir, bl, "ff1")    != 0) fails++;

        /* fc2 is [H, FD] */
        if (emit_slice(ctx, fc2, 0, H, FD, outdir, bl, "ff2")    != 0) fails++;
        if (emit_scale(ctx, fc2s, 0, H, outdir, bl, "ff2")       != 0) fails++;

        printf("block %d done\n", bl);
        fflush(stdout);
    }

    wst_close(ctx);
    printf("\n%s: %d block(s), failures=%d\n", fails ? "FAILED" : "OK", b1 - b0 + 1, fails);
    return fails ? 1 : 0;
}
