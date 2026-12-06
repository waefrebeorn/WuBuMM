/* tools/emit_h3_scales.c — write the per-matrix int8 scale files the engine loads.
 *
 * WHY: tools/export_h3_int8.c in byte-copy mode writes only block_N_<label>.i8. The engine also
 * loads block_N_<label>.scale (one f32 per int8 row). The checkpoint already stores those as
 * <tensor>.weight_scale with shape [rows,1], so no re-quantisation is needed — the rows just have to
 * be sliced the same way the i8 rows were.
 *
 * Slice mapping (must match export_h3_int8.c exactly):
 *   q   = qkv_proj.weight_scale rows [0, IH)
 *   k   = qkv_proj.weight_scale rows [IH, 2*IH)
 *   v   = qkv_proj.weight_scale rows [2*IH, 3*IH)
 *   out = out_proj.weight_scale rows [0, H)
 *   ff1 = fc1.weight_scale rows [0, FD)          (gate half, matching the exporter's label order)
 *   ffg = fc1.weight_scale rows [FD, 2*FD)       (up half)
 *   ff2 = fc2.weight_scale rows [0, H)
 *
 * Build: cc -std=c11 -O2 -Isrc tools/emit_h3_scales.c src/wubumm_st.c -o build/emit_h3_scales.exe
 * Usage: emit_h3_scales <checkpoint.safetensors> <outdir> [layers]
 */
#include "wubumm_st.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int write_slice(wst_ctx_t *ctx, const wst_tensor_t *t, size_t row0, size_t nrows,
                       const char *outdir, int block, const char *label)
{
    const float *raw = (const float *)wst_tensor_raw(ctx, t);
    if (!raw) { fprintf(stderr, "FAIL raw %s b%d\n", label, block); return -1; }
    char path[512];
    snprintf(path, sizeof path, "%s/block_%d_%s.scale", outdir, block, label);
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return -1; }
    const size_t n = fwrite(raw + row0, sizeof(float), nrows, f);
    fclose(f);
    return (n == nrows) ? 0 : -1;
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s <checkpoint> <outdir> [layers]\n", argv[0]); return 1; }
    const int layers = (argc > 3) ? atoi(argv[3]) : 50;

    wst_ctx_t *ctx = wst_open(argv[1]);
    if (!ctx) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }

    int done = 0;
    for (int b = 0; b < layers; b++) {
        char nm[256];
        snprintf(nm, sizeof nm, "blocks.%d.attn.qkv_proj.weight_scale", b);
        const wst_tensor_t *qkv = wst_find_tensor(ctx, nm);
        snprintf(nm, sizeof nm, "blocks.%d.attn.out_proj.weight_scale", b);
        const wst_tensor_t *out = wst_find_tensor(ctx, nm);
        snprintf(nm, sizeof nm, "blocks.%d.mlp.fc1.weight_scale", b);
        const wst_tensor_t *fc1 = wst_find_tensor(ctx, nm);
        snprintf(nm, sizeof nm, "blocks.%d.mlp.fc2.weight_scale", b);
        const wst_tensor_t *fc2 = wst_find_tensor(ctx, nm);
        if (!qkv || !out || !fc1 || !fc2) {
            fprintf(stderr, "block %d: scale tensors missing (qkv=%p out=%p fc1=%p fc2=%p)\n",
                    b, (const void *)qkv, (const void *)out, (const void *)fc1, (const void *)fc2);
            continue;
        }

        /* rows come from each tensor's own shape: no constants to get wrong */
        const size_t rq = (size_t)qkv->shape[0];
        const size_t ro = (size_t)out->shape[0];
        const size_t rf1 = (size_t)fc1->shape[0];
        const size_t rf2 = (size_t)fc2->shape[0];
        const size_t IH = rq / 3, H = ro, FD = rf1 / 2;

        if (rq % 3 || rf1 % 2 || rf2 != H) {
            fprintf(stderr, "block %d: unexpected shapes qkv=%zu out=%zu fc1=%zu fc2=%zu\n",
                    b, rq, ro, rf1, rf2);
            continue;
        }

        int ok = 1;
        ok &= write_slice(ctx, qkv, 0,        IH, argv[2], b, "q")    == 0;
        ok &= write_slice(ctx, qkv, IH,       IH, argv[2], b, "k")    == 0;
        ok &= write_slice(ctx, qkv, 2 * IH,   IH, argv[2], b, "v")    == 0;
        ok &= write_slice(ctx, out, 0,        H,  argv[2], b, "out")  == 0;
        ok &= write_slice(ctx, fc1, 0,        FD, argv[2], b, "ff1")  == 0;
        ok &= write_slice(ctx, fc1, FD,       FD, argv[2], b, "ffg")  == 0;
        ok &= write_slice(ctx, fc2, 0,        H,  argv[2], b, "ff2")  == 0;
        if (ok) done++;
        else fprintf(stderr, "block %d: partial write\n", b);
    }

    wst_close(ctx);
    printf("blocks with complete scale sets: %d/%d\n", done, layers);
    return (done == layers) ? 0 : 1;
}
