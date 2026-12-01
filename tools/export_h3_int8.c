/*
 * tools/export_h3_int8.c — export the per-layer weight files that the INT8 engine path expects.
 *
 * WHY THIS EXISTS / WHAT CHANGED
 *   The original version claimed a byte copy was possible because "the checkpoint already stores
 *   weights as INT8 packed four-per-uint32 with a per-row float scale". Measured on
 *   minimax_h3_pi4step_f16.safetensors that is FALSE: blocks.N.attn.qkv_proj.weight is F16 with
 *   2.000 bytes/element, and its weight_scale is vestigial (dividing rows by it gives max|q| up to
 *   292; values sit on an f16 lattice, not an int8 grid). So feeding the int8 engine from that file
 *   is a real quantisation, and this tool now does it and MEASURES it:
 *
 *     --copy       byte mode, only for a checkpoint that really is int8-packed
 *     --quantise   fp16/bf16/f32 -> int8, scale = max|row|/127, q = round(w/scale), clamp [-127,127]
 *     default      auto: byte copy only when the tensor dtype is int8, otherwise quantise
 *
 * WHAT THE ENGINE NEEDS (read out of src/wubumm_h3_engine.c, not assumed) — 20 files per block:
 *     block_<n>_{q,k,v,out,ffg,ff1,ff2}.i8/.scale   INT8 rows + per-row fp32 scale
 *     block_<n>_nq_w.f32 / nk_w.f32                  head-dim q/k norms  [128]
 *     block_<n>_norm1_w.f32 / norm2_w.f32            block norms         [H]
 *     block_<n>_adaln_w.f32 / adaln_b.f32            [18*H, 8] / [18*H]
 *   plus once: rope_inv_freq.f32  [16]
 *   18*H = 96768 and te_dim = 8 match the engine's constants exactly, so the mapping is confirmed.
 *
 * USAGE
 *   export_h3_int8 <checkpoint.safetensors> <outdir> [--list] [--block N] [--layers N]
 *                  [--quantise | --copy] [--convrot]
 *
 * Build: cc -std=c11 -O2 tools/export_h3_int8.c src/wubumm_st.c -o build/export_h3_int8.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "wubumm_st.h"
#include "wubumm_h3_convrot.h"

#define H_DEF   5376
#define IH_DEF  7168
#define FD_DEF  14336

static int64_t H = H_DEF, IH = IH_DEF, FD = FD_DEF;
static int g_quantise = -1;              /* -1 auto, 1 force quantise, 0 byte copy */
static int g_convrot = 0;                /* rotate each row by the regular Hadamard before rounding */
static double g_worst_rel = 0.0;
static char g_worst_name[160] = "-";

static int write_bytes(const char *path, const void *data, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "FAIL open %s\n", path); return -1; }
    size_t w = fwrite(data, 1, n, f);
    fclose(f);
    if (w != n) { fprintf(stderr, "FAIL write %s (%zu of %zu)\n", path, w, n); return -1; }
    return 0;
}

static const wst_tensor_t *need(wst_ctx_t *ctx, char *buf, size_t bufsz, const char *fmt,
                                int block, const char *what)
{
    snprintf(buf, bufsz, fmt, block);
    const wst_tensor_t *t = wst_find_tensor(ctx, buf);
    if (!t) fprintf(stderr, "MISSING %s (looked for '%s')\n", what, buf);
    return t;
}

/* Any checkpoint dtype (f16/bf16/f32) -> fp32 file. block < 0 means "global" (no block_ prefix). */
static int emit_f32(wst_ctx_t *ctx, const wst_tensor_t *t, const char *outdir, int block,
                    const char *label)
{
    char path[512];
    size_t n = (size_t)t->n_elements;
    float *buf = (float *)malloc(n * sizeof(float));
    if (!buf) { fprintf(stderr, "OOM %s\n", label); return -1; }
    if (!wst_read_tensor_f32(ctx, t, buf)) {
        free(buf);
        fprintf(stderr, "FAIL read %s\n", label);
        return -1;
    }
    if (block >= 0) snprintf(path, sizeof path, "%s/block_%d_%s.f32", outdir, block, label);
    else snprintf(path, sizeof path, "%s/%s.f32", outdir, label);
    int rc = write_bytes(path, buf, n * sizeof(float));
    if (rc == 0) printf("  %-44s f32 n=%zu\n", path, n);
    free(buf);
    return rc;
}

/* One naming rule for weight files: blocks are block_<n>_<label>, model-level tensors are plain
 * <label>. The engine loads them by these exact names, so a mismatch here is a silently absent
 * weight, not a compile error. */
static void wpath(char *path, size_t cap, const char *outdir, int block, const char *label,
                  const char *ext)
{
    if (block >= 0) snprintf(path, cap, "%s/block_%d_%s.%s", outdir, block, label, ext);
    else            snprintf(path, cap, "%s/%s.%s", outdir, label, ext);
}

/* Byte copy of rows [row0, row0+nrows) of an INT8 matrix (cols bytes per row). */
static int emit_slice_bytes(wst_ctx_t *ctx, const wst_tensor_t *w, int64_t row0, int64_t nrows,
                            int64_t cols, const char *outdir, int block, const char *label)
{
    char path[512];
    const uint8_t *base = (const uint8_t *)wst_tensor_raw(ctx, w);
    if (!base) { fprintf(stderr, "FAIL raw %s\n", label); return -1; }
    wpath(path, sizeof path, outdir, block, label, "i8");
    return write_bytes(path, base + (size_t)row0 * (size_t)cols, (size_t)nrows * (size_t)cols);
}

/* Quantise rows [row0, row0+nrows) x cols to int8 with a per-row scale, and report the error. */
static int quantise_rows(wst_ctx_t *ctx, const wst_tensor_t *w, int64_t row0, int64_t nrows,
                         int64_t cols, const char *outdir, int block, const char *label)
{
    char path[512];
    const int64_t total_rows = (int64_t)w->shape[0];
    if (row0 + nrows > total_rows) {
        fprintf(stderr, "FAIL %s: rows %lld+%lld > %lld\n", label, (long long)row0,
                (long long)nrows, (long long)total_rows);
        return -1;
    }
    size_t total = (size_t)w->n_elements;
    float *full = (float *)malloc(total * sizeof(float));
    int8_t *q = (int8_t *)malloc((size_t)nrows * (size_t)cols);
    float *sc = (float *)malloc((size_t)nrows * sizeof(float));
    if (!full || !q || !sc) {
        fprintf(stderr, "OOM %s (%zu floats)\n", label, total);
        free(full); free(q); free(sc);
        return -1;
    }
    if (!wst_read_tensor_f32(ctx, w, full)) {
        fprintf(stderr, "FAIL read %s\n", label);
        free(full); free(q); free(sc);
        return -1;
    }

    double worst_abs = 0.0, worst_rel = 0.0, sum_abs = 0.0;
    double mat_err = 0.0, mat_sig = 0.0;   /* matrix-level S/N: the honest headline number */
    int64_t clipped = 0;
    if (g_convrot && (cols % WUBUMM_H3_CONVROT_GROUP) != 0) {
        fprintf(stderr, "FAIL %s: cols %lld is not a multiple of the ConvRot group %d\n",
                label, (long long)cols, WUBUMM_H3_CONVROT_GROUP);
        free(full); free(q); free(sc);
        return -1;
    }
    for (int64_t r = 0; r < nrows; r++) {
        float *src = full + (size_t)(row0 + r) * (size_t)cols;
        /* ConvRot: rotate the row into the Hadamard basis *before* measuring its range, so the
         * per-row scale sees the spreads-outliers distribution. The engine rotates every activation
         * the same way; H is orthonormal so the dot product is unchanged by the pairing. */
        if (g_convrot && wubumm_h3_convrot_rotate(src, (size_t)cols) != 0) {
            fprintf(stderr, "FAIL %s: rotation rejected %lld columns\n", label, (long long)cols);
            free(full); free(q); free(sc);
            return -1;
        }
        float amax = 0.0f;
        for (int64_t c = 0; c < cols; c++) {
            float a = fabsf(src[c]);
            if (a > amax) amax = a;
        }
        float s = amax > 0.0f ? amax / 127.0f : 1.0f;
        sc[r] = s;
        int8_t *dst = q + (size_t)r * (size_t)cols;
        for (int64_t c = 0; c < cols; c++) {
            long v = lrintf(src[c] / s);
            if (v > 127) { v = 127; clipped++; }
            if (v < -127) { v = -127; clipped++; }
            dst[c] = (int8_t)v;
        }
        double sq_err = 0.0, sq_sig = 0.0;
        for (int64_t c = 0; c < cols; c++) {
            double d = fabs((double)dst[c] * (double)s - (double)src[c]);
            double e = (double)dst[c] * (double)s - (double)src[c];
            sum_abs += d;
            sq_err += e * e;
            sq_sig += (double)src[c] * (double)src[c];
            if (d > worst_abs) worst_abs = d;
        }
        mat_err += sq_err;
        mat_sig += sq_sig;
        /* The interesting figure is the quantiser's S/N over the whole row, not max_error/amax: that
         * ratio is bounded by 0.5/127 for *any* rounding and therefore cannot show an improvement.
         * RMS error against RMS signal does, and is the number that decides parity. */
        if (sq_sig > 0.0) {
            double rel = sqrt(sq_err / sq_sig);
            if (rel > worst_rel) worst_rel = rel;
        }
    }

    wpath(path, sizeof path, outdir, block, label, "i8");
    if (write_bytes(path, q, (size_t)nrows * (size_t)cols) != 0) {
        free(full); free(q); free(sc);
        return -1;
    }
    wpath(path, sizeof path, outdir, block, label, "scale");
    if (write_bytes(path, sc, (size_t)nrows * sizeof(float)) != 0) {
        free(full); free(q); free(sc);
        return -1;
    }

    double mean_abs = (nrows > 0 && cols > 0) ? sum_abs / (double)(nrows * cols) : 0.0;
    /* `mrel` is the whole-matrix S/N and is the number that decides parity. `wrow` is the worst single
     * row: a row whose signal is tiny can round badly while contributing nothing to the output, so
     * reporting only the row worst once produced a scary "2.182e-01" for a matrix whose true rms-rel
     * was 1.5e-02 (verified independently against the checkpoint). Print both, rank by mrel. */
    double mrel = mat_sig > 0.0 ? sqrt(mat_err / mat_sig) : 0.0;
    printf("  block %-2d %-4s int8 %lldx%lld  max_abs=%.3e mean_abs=%.3e mrel=%.3e wrow=%.3e clipped=%lld\n",
           block, label, (long long)nrows, (long long)cols, worst_abs, mean_abs, mrel, worst_rel,
           (long long)clipped);
    if (mrel > g_worst_rel) {
        g_worst_rel = mrel;
        snprintf(g_worst_name, sizeof g_worst_name, "block %d %s", block, label);
    }
    free(full);
    free(q);
    free(sc);
    return 0;
}

/* Dispatch: int8 tensor (or --copy) -> byte slice; anything else -> quantise. */
static int emit_weight(wst_ctx_t *ctx, const wst_tensor_t *w, int64_t row0, int64_t nrows,
                       int64_t cols, const char *outdir, int block, const char *label)
{
    int byte_mode = (g_quantise == 0) || (g_quantise == -1 && w->dtype == WST_I8);
    if (byte_mode) {
        if (w->dtype != WST_I8) {
            fprintf(stderr, "FAIL %s: --copy asked for dtype %d (not int8)\n", label, (int)w->dtype);
            return -1;
        }
        return emit_slice_bytes(ctx, w, row0, nrows, cols, outdir, block, label);
    }
    return quantise_rows(ctx, w, row0, nrows, cols, outdir, block, label);
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s <checkpoint.safetensors> <outdir> [--list] [--block N] "
                        "[--layers N] [--quantise|--copy]\n", argv[0]);
        return 2;
    }
    const char *ckpt = argv[1];
    const char *outdir = argv[2];
    int do_list = 0, only_block = -1, layers = 50, model_only = 0;

    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--list")) do_list = 1;
        else if (!strcmp(argv[i], "--quantise")) g_quantise = 1;
        else if (!strcmp(argv[i], "--copy")) g_quantise = 0;
        else if (!strcmp(argv[i], "--convrot")) g_convrot = 1;
        else if (!strcmp(argv[i], "--block") && i + 1 < argc) only_block = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) layers = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--model-only")) model_only = 1;
    }

    wst_ctx_t *ctx = wst_open(ckpt);
    if (!ctx) { fprintf(stderr, "FAIL open checkpoint %s\n", ckpt); return 1; }

    if (do_list) {
        int64_t n = wst_n_tensors(ctx);
        printf("tensors: %lld\n", (long long)n);
        for (int64_t i = 0; i < n; i++) {
            const wst_tensor_t *t = wst_tensor_by_index(ctx, i);
            if (!t) continue;
            if (strncmp(t->name, "blocks.", 7) == 0) {
                int b = atoi(t->name + 7);
                if (b != 0) continue;
            }
            printf("  %-52s dtype=%d dims=%d nelem=%llu shape=[%llu,%llu]\n", t->name, (int)t->dtype,
                   t->n_dims, (unsigned long long)t->n_elements,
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
        printf("checkpoint: %s\n", ckpt);
        printf("inferred: H=%lld IH=%lld FD=%lld  mode=%s\n", (long long)H, (long long)IH,
               (long long)FD, g_quantise == 0 ? "copy" : (g_quantise == 1 ? "quantise" : "auto"));
    }

    /* Model-level files (emitted once, next to the blocks): the final layer, the latent patch
     * projection and the AdaLN timestep curve. Without these the engine can load all 50 blocks and
     * still have nothing to turn hidden states into latents. */
    {
        struct { const char *tname; const char *label; } model_files[] = {
            {"final_layer.norm.weight",       "final_layer_norm_weight"},
            {"final_layer.video_out.weight",  "final_layer_video_out_weight"},
            {"final_layer.video_out.bias",    "final_layer_video_out_bias"},
            {"video_patch_proj.weight",       "video_patch_proj_weight"},
            {"video_patch_proj.bias",         "video_patch_proj_bias"},
            /* Audio half of the reference model. The packed sequence always carries audio rows (tag 2)
             * and `MiniMaxH3DiTModel.forward` requires audio_x, so an engine without these is missing
             * attention context, not just an output head. */
            {"audio_patch_proj.weight",       "audio_patch_proj_weight"},
            {"audio_patch_proj.bias",         "audio_patch_proj_bias"},
            {"final_layer.audio_out.weight",  "final_layer_audio_out_weight"},
            {"final_layer.audio_out.bias",    "final_layer_audio_out_bias"},
            {"adaln_t_table",                 "adaln_t_table"},
            {"final_layer.adaln_proj.linear.weight", "final_layer_adaln_w"},
            {"final_layer.adaln_proj.linear.bias",   "final_layer_adaln_b"},
        };
        for (size_t i = 0; i < sizeof model_files / sizeof model_files[0]; i++) {
            const wst_tensor_t *t = wst_find_tensor(ctx, model_files[i].tname);
            if (!t) {
                fprintf(stderr, "FAIL missing model tensor %s\n", model_files[i].tname);
                wst_close(ctx);
                return 1;
            }
            if (emit_f32(ctx, t, outdir, -1, model_files[i].label) != 0) { wst_close(ctx); return 1; }
        }
    }

    /* Conditioning stage: condition_proj + the two token-refiner blocks (see
     * reference MiniMaxH3DiTModel._encode_condition: text[5120] -> condition_proj -> token_refiner
     * -> the text rows of the packed sequence). Quantised like the DiT blocks; the norms stay f32.
     * Without this stage the engine feeds raw text embeddings into a model that expects refined,
     * projected conditioning. */
    {
        char nm[256];
        const wst_tensor_t *cpw = need(ctx, nm, sizeof nm, "condition_proj.weight", -1, "condition_proj");
        const wst_tensor_t *cpb = wst_find_tensor(ctx, "condition_proj.bias");
        if (emit_weight(ctx, cpw, 0, H, 5120, outdir, -1, "condition_proj") != 0) { wst_close(ctx); return 1; }
        if (cpb && emit_f32(ctx, cpb, outdir, -1, "condition_proj_bias") != 0) { wst_close(ctx); return 1; }

        for (int r = 0; r < 2; r++) {
            const wst_tensor_t *qkv = need(ctx, nm, sizeof nm, "token_refiner.blocks.%d.attn.qkv_proj.weight", r, "refiner qkv");
            const wst_tensor_t *out = need(ctx, nm, sizeof nm, "token_refiner.blocks.%d.attn.out_proj.weight", r, "refiner out");
            const wst_tensor_t *fc1 = need(ctx, nm, sizeof nm, "token_refiner.blocks.%d.mlp.fc1.weight", r, "refiner fc1");
            const wst_tensor_t *fc2 = need(ctx, nm, sizeof nm, "token_refiner.blocks.%d.mlp.fc2.weight", r, "refiner fc2");
            char lab[64];
#define REF(suffix) (snprintf(lab, sizeof lab, "refiner_b%d_%s", r, suffix), lab)
            int f = 0;
            f += emit_weight(ctx, qkv, 0, IH, H, outdir, -1, REF("q")) != 0;
            f += emit_weight(ctx, qkv, IH, IH, H, outdir, -1, REF("k")) != 0;
            f += emit_weight(ctx, qkv, 2 * IH, IH, H, outdir, -1, REF("v")) != 0;
            f += emit_weight(ctx, out, 0, H, IH, outdir, -1, REF("out")) != 0;
            /* fc1 is chunked as (gate, up) in that order (attention.py _silu_mul:
             * `gate, up = hidden.chunk(2, dim=-1)`), so gate = rows [0, FD) and up = [FD, 2FD).
             * The labels used to be the other way round, which swapped gate and up in every MLP. */
            f += emit_weight(ctx, fc1, 0, FD, H, outdir, -1, REF("ff1")) != 0;
            f += emit_weight(ctx, fc1, FD, FD, H, outdir, -1, REF("ffg")) != 0;
            f += emit_weight(ctx, fc2, 0, H, FD, outdir, -1, REF("ff2")) != 0;
#undef REF
            const wst_tensor_t *qn = wst_find_tensor(ctx, (snprintf(nm, sizeof nm, "token_refiner.blocks.%d.attn.q_norm.weight", r), nm));
            const wst_tensor_t *kn = wst_find_tensor(ctx, (snprintf(nm, sizeof nm, "token_refiner.blocks.%d.attn.k_norm.weight", r), nm));
            const wst_tensor_t *n1 = wst_find_tensor(ctx, (snprintf(nm, sizeof nm, "token_refiner.blocks.%d.norm1.weight", r), nm));
            const wst_tensor_t *n2 = wst_find_tensor(ctx, (snprintf(nm, sizeof nm, "token_refiner.blocks.%d.norm2.weight", r), nm));
            if (!qn || !kn || !n1 || !n2) { fprintf(stderr, "FAIL refiner %d norms missing\n", r); wst_close(ctx); return 1; }
            if (!f) {
                char l2[64];
                snprintf(l2, sizeof l2, "refiner_b%d_qn", r); if (emit_f32(ctx, qn, outdir, -1, l2) != 0) return 1;
                snprintf(l2, sizeof l2, "refiner_b%d_kn", r); if (emit_f32(ctx, kn, outdir, -1, l2) != 0) return 1;
                snprintf(l2, sizeof l2, "refiner_b%d_norm1", r); if (emit_f32(ctx, n1, outdir, -1, l2) != 0) return 1;
                snprintf(l2, sizeof l2, "refiner_b%d_norm2", r); if (emit_f32(ctx, n2, outdir, -1, l2) != 0) return 1;
            } else {
                fprintf(stderr, "FAIL refiner block %d weights\n", r);
                wst_close(ctx);
                return 1;
            }
        }
        const wst_tensor_t *tn = wst_find_tensor(ctx, "token_refiner.final_norm.weight");
        if (!tn || emit_f32(ctx, tn, outdir, -1, "token_refiner_final_norm") != 0) {
            fprintf(stderr, "FAIL token_refiner.final_norm\n");
            wst_close(ctx);
            return 1;
        }
    }

    /* Global rope table: the model reads this buffer, it does not recompute it. */
    {
        const wst_tensor_t *inv = wst_find_tensor(ctx, "rope.inv_freq");
        if (inv) {
            if (emit_f32(ctx, inv, outdir, -1, "rope_inv_freq") != 0) { wst_close(ctx); return 1; }
        } else {
            fprintf(stderr, "WARN no rope.inv_freq; the engine falls back to 10000^(-i/16)\n");
        }
    }

    if (model_only) {
        wst_close(ctx);
        printf("model files written to %s\n", outdir);
        return 0;
    }

    int fails = 0, blocks_done = 0;
    for (int bl = b0; bl <= b1; bl++) {
        char nm[256];
        const wst_tensor_t *qkv = need(ctx, nm, sizeof nm, "blocks.%d.attn.qkv_proj.weight", bl, "qkv weight");
        const wst_tensor_t *out = need(ctx, nm, sizeof nm, "blocks.%d.attn.out_proj.weight", bl, "out weight");
        const wst_tensor_t *fc1 = need(ctx, nm, sizeof nm, "blocks.%d.mlp.fc1.weight", bl, "fc1 weight");
        const wst_tensor_t *fc2 = need(ctx, nm, sizeof nm, "blocks.%d.mlp.fc2.weight", bl, "fc2 weight");
        const wst_tensor_t *qn = need(ctx, nm, sizeof nm, "blocks.%d.attn.q_norm.weight", bl, "q_norm");
        const wst_tensor_t *kn = need(ctx, nm, sizeof nm, "blocks.%d.attn.k_norm.weight", bl, "k_norm");
        const wst_tensor_t *n1 = need(ctx, nm, sizeof nm, "blocks.%d.norm1.weight", bl, "norm1");
        const wst_tensor_t *n2 = need(ctx, nm, sizeof nm, "blocks.%d.norm2.weight", bl, "norm2");
        const wst_tensor_t *aw = need(ctx, nm, sizeof nm, "blocks.%d.adaln_proj.linear.weight", bl, "adaln_w");
        const wst_tensor_t *ab = need(ctx, nm, sizeof nm, "blocks.%d.adaln_proj.linear.bias", bl, "adaln_b");
        if (!qkv || !out || !fc1 || !fc2 || !qn || !kn || !n1 || !n2 || !aw || !ab) { fails++; continue; }

        int blk_fail = 0;
        /* qkv is [3*IH, H] fused; split into q,k,v each [IH, H] */
        blk_fail += emit_weight(ctx, qkv, 0,    IH, H, outdir, bl, "q")   != 0;
        blk_fail += emit_weight(ctx, qkv, IH,   IH, H, outdir, bl, "k")   != 0;
        blk_fail += emit_weight(ctx, qkv, 2*IH, IH, H, outdir, bl, "v")   != 0;
        /* out is [H, IH] */
        blk_fail += emit_weight(ctx, out, 0, H, IH, outdir, bl, "out")    != 0;
        /* fc1 is [2*FD, H] = gate|up */
        /* gate = rows [0, FD), up = [FD, 2FD); see attention.py _silu_mul. */
        blk_fail += emit_weight(ctx, fc1, 0,  FD, H, outdir, bl, "ff1")   != 0;
        blk_fail += emit_weight(ctx, fc1, FD, FD, H, outdir, bl, "ffg")   != 0;
        /* fc2 is [H, FD] */
        blk_fail += emit_weight(ctx, fc2, 0, H, FD, outdir, bl, "ff2")    != 0;

        /* fp32 side tensors the engine loads per block */
        blk_fail += emit_f32(ctx, qn, outdir, bl, "nq_w")    != 0;
        blk_fail += emit_f32(ctx, kn, outdir, bl, "nk_w")    != 0;
        blk_fail += emit_f32(ctx, n1, outdir, bl, "norm1_w") != 0;
        blk_fail += emit_f32(ctx, n2, outdir, bl, "norm2_w") != 0;
        blk_fail += emit_f32(ctx, aw, outdir, bl, "adaln_w") != 0;
        blk_fail += emit_f32(ctx, ab, outdir, bl, "adaln_b") != 0;

        if (blk_fail) {
            fprintf(stderr, "FAIL block %d: %d file(s) not written\n", bl, blk_fail);
            fails++;
        } else {
            blocks_done++;
            printf("block %d done (20 files)\n", bl);
        }
        fflush(stdout);
    }

    wst_close(ctx);
    printf("\n%s: %d/%d block(s), failures=%d, worst relative quantisation error=%.3e (%s)\n",
           fails ? "FAILED" : "OK", blocks_done, b1 - b0 + 1, fails, g_worst_rel, g_worst_name);

    /* The engine picks the activation basis from <dir>/convrot and requires a 1 there. Writing it here
     * is what makes a directory self-describing: rotated weights running against unrotated
     * activations is silent garbage (measured 50-block cos 0.005150244), and a stale flag left on a
     * plain export is the same trap in reverse. */
    {
        char flag[2048];
        snprintf(flag, sizeof flag, "%s/convrot", outdir);
        if (g_convrot) {
            FILE *ff = fopen(flag, "wb");
            if (ff) {
                fputs("1", ff);
                fclose(ff);
                printf("convrot flag written: %s\n", flag);
            } else {
                fprintf(stderr, "FAIL: cannot write the convrot flag %s\n", flag);
            }
        } else if (remove(flag) == 0) {
            printf("convrot flag removed: %s\n", flag);
        }
    }
    return fails ? 1 : 0;
}
