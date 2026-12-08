/* h3vk2_blockw.c — see h3vk2_blockw.h. Split out of h3vk2_safetensors_v2.c. */
#include "h3vk2_blockw.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>      /* fabs: used by the dequant range check; -std=c11 makes the implicit decl an error */
#if defined(_M_X64)
#include <immintrin.h> /* F16C conversions in pi3_fold_widen */
#endif
#include <time.h>
/* Per-matrix copy timing. The loader measures 196 ms for 385 MB = 1.88 GB/s, and a single bulk copy of the
 * same bytes measures 59.9 ms = 6.02 GB/s, while two copies measure 188 ms = 1.91 GB/s. So the loader looks
 * like two passes. These four counters say which pass is which, per block. */
static double g_wl_ms[4];
static long   g_wl_blk = -1;
static double wl_now(void) { return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC; }

#include "h3vk2_pi3.h"
#include "h3vk2_f16.h"   /* sim_i8_roundtrip_f16 (H3_SIM_I8 oracle) */


/* OFFLINE PACK CACHE HIT TEST. When H3_I4_CACHE holds this block's packed codes, the int8 fc1/fc2
 * weights do not have to be read at all: they exist only to be packed. Those two tensors are
 * 231 MB/block (11.5 GB per run), so skipping them is the difference between warm int4 trailing
 * int8 and beating it. Names must match h3_i4g_pack_upload() exactly. A size mismatch is treated
 * as a miss so a stale/truncated file can never be consumed silently. */
static int i4_cache_have(const char *dir, int bi, int N, int K, unsigned G) {
    char p[600];
    size_t expect = (size_t)N * (size_t)(K / 2) + (size_t)N * (size_t)(K / (int)G) * sizeof(float);
    {
        const char *stamp = getenv("H3_I4_CACHE_STAMP");
        snprintf(p, sizeof p, "%s/i4_%s_bl%03d_N%d_K%d_G%u.bin", dir,
                 (stamp && *stamp) ? stamp : "nostamp", bi, N, K, G);
    }
    FILE *f = fopen(p, "rb");
    if (!f) return 0;
    int ok = 0;
    if (fseek(f, 0, SEEK_END) == 0) {
        long sz = ftell(f);
        if (sz >= 0 && (size_t)sz == expect) ok = 1;
    }
    fclose(f);
    return ok;
}

static float bw_h2f(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (!mant) return sign ? -0.0f : 0.0f;
        exp = 1;
        while (!(mant & 0x400u)) { mant <<= 1; exp--; }
        mant &= 0x3ffu;
        bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &bits, 4); return f;
}

/* Fold one pi3 LoRA into a weight tensor. With a widen f16 view present (*viewp
 * borrowed from the mmap, read-only): make an owned f16 copy, apply the delta via
 * an f32 temp, cast back, and hand ownership to the caller via lora_owned_mask bit.
 * swap_halves swaps the copy's row halves first (fc1 [up;gate] adapter layout).
 * Without a view (int8 dequant path): fold the f32 array in place. Returns
 * pi3_apply_lora's code (1 applied, 0 absent, -1 fatal). */
static int pi3_fold_widen(const uint16_t **viewp, float *arr, const char *lname,
                          int out_dim, int in_dim, int swap_halves, uint32_t bit, BlockWeights *bw) {
    if (!*viewp) {
        if (getenv("H3_PI3_GPU_FOLD")) return 0; /* upload-section GPU fold targets arr */
        return pi3_apply_lora(lname, arr, out_dim, in_dim, 0);
    }
    size_t n = (size_t)out_dim * (size_t)in_dim;
    uint16_t *copy = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!copy) {
        fprintf(stderr, "FAIL: pi3 fold alloc for %s (%zu MB)\n", lname, n * 2 / 1048576);
        return -1;
    }
    wubumm_st_copy_pf(copy, *viewp, n * sizeof(uint16_t));  /* fault-parallel (see wubumm_st_copy_pf) */
    if (swap_halves) {
        size_t half = n / 2;
        for (size_t i = 0; i < half; i++) { uint16_t t = copy[i]; copy[i] = copy[i + half]; copy[i + half] = t; }
    }
    if (getenv("H3_PI3_GPU_FOLD")) {
        /* Copy (+swap) only: pi3_fold_block_gpu applies the delta on Vulkan at upload. */
        char nm[300], kb[256];
        snprintf(nm, sizeof nm, "%s.lora_A.weight", lname);
        if (!swap_halves && !pi3_key(nm, kb, sizeof kb)) { free(copy); return 0; }
        *viewp = copy;
        bw->lora_owned_mask |= bit;
        return 2;
    }
    float *tmp = (float *)malloc(n * sizeof(float));
    if (!tmp) {
        fprintf(stderr, "FAIL: pi3 fold alloc for %s (%zu MB)\n", lname, n * 6 / 1048576);
        free(copy); return -1;
    }
#if defined(_M_X64)
    { size_t i = 0;
      for (; i + 8 <= n; i += 8) {
          __m128i hv = _mm_loadu_si128((const __m128i *)(copy + i));
          _mm256_storeu_ps(tmp + i, _mm256_cvtph_ps(hv));
      }
      for (; i < n; i++) tmp[i] = bw_h2f(copy[i]);
    }
#else
    for (size_t i = 0; i < n; i++) tmp[i] = bw_h2f(copy[i]);
#endif
    int rc = pi3_apply_lora(lname, tmp, out_dim, in_dim, 0);
    if (rc < 0) { free(copy); free(tmp); return -1; }
    if (rc == 0 && !swap_halves) { free(copy); free(tmp); return 0; }
#if defined(_M_X64)
    { size_t i = 0;
      for (; i + 8 <= n; i += 8) {
          __m128i hv = _mm256_cvtps_ph(_mm256_loadu_ps(tmp + i), _MM_FROUND_TO_NEAREST_INT);
          _mm_storeu_si128((__m128i *)(copy + i), hv);
      }
      for (; i < n; i++) copy[i] = f2h(tmp[i]);
    }
#else
    for (size_t i = 0; i < n; i++) copy[i] = f2h(tmp[i]);
#endif
    free(tmp);
    { const char *dp = getenv("H3_PI3_FOLD_DUMP");
      if (dp) {
          int bi2 = atoi(lname + 7);
          char tag = strstr(lname, "fc1") ? '1' : (strstr(lname, "fc2") ? '2' : 'o');
          char dp2[600]; snprintf(dp2, sizeof dp2, "%s_%d_%c", dp, bi2, tag);
          FILE *df = fopen(dp2, "wb");
          if (df) { fwrite(copy, sizeof(uint16_t), (size_t)64 * in_dim, df); fclose(df); }
      } }
    *viewp = copy;
    bw->lora_owned_mask |= bit;
    return 1;
}

int h3vk2_blockw_load(h3vk2_wload *wl, wubumm_st_t *st, int bi,
                      const h3vk2_bwdims *d, int gpu_dequant, int gpu_widen, BlockWeights *bw) {
    char name[256];
    int wq_bytes = d->IH * d->H;
    int wf_bytes = d->FD * d->H;

    /* Load weights as INT8, then dequantize to FP32 */
    bw->qkv_i8 = bw->out_i8 = bw->fc1_i8 = bw->fc2_i8 = NULL;
    bw->qkv_f16 = bw->out_f16 = bw->fc1_f16 = bw->fc2_f16 = NULL;
    bw->lora_folded = 0;
    bw->lora_owned_mask = 0;
    bw->qkv = malloc(3 * wq_bytes * sizeof(float));
    if (!bw->qkv) { fprintf(stderr, "FAIL: malloc qkv failed (need %zu MB)\n", 3 * wq_bytes * sizeof(float) / 1024 / 1024); return -1; }
    bw->out = malloc(wq_bytes * sizeof(float));
    bw->fc1 = malloc(2 * wf_bytes * sizeof(float));
    bw->fc2 = malloc(wf_bytes * sizeof(float));
    if (!bw->out || !bw->fc1 || !bw->fc2) {
        fprintf(stderr, "FAIL: malloc block %d weights failed (need %zu MB host)\n",
                bi, (3 * wq_bytes + wq_bytes + 2 * wf_bytes + wf_bytes) / 1024 / 1024);
        return -1;
    }
    bw->qkv_scale = malloc(3 * d->IH * sizeof(float));
    bw->out_scale = malloc(d->H * sizeof(float));
    bw->fc1_scale = malloc(2 * d->FD * sizeof(float));
    bw->fc2_scale = malloc(d->H * sizeof(float));
    bw->adaln_w = malloc(d->ADALN_SZ * d->TE * sizeof(float));
    bw->adaln_b = malloc(d->ADALN_SZ * sizeof(float));
    bw->norm1 = malloc(d->H * sizeof(float));
    bw->norm2 = malloc(d->H * sizeof(float));
    bw->norm_q = malloc(d->HDIM * sizeof(float));
    bw->norm_k = malloc(d->HDIM * sizeof(float));

    g_wl_ms[0] = g_wl_ms[1] = g_wl_ms[2] = g_wl_ms[3] = 0.0;
    g_wl_blk = bi;
    int8_t *tmp = malloc(3 * wq_bytes);
    /* sc is reused as the staging buffer for EVERY matrix's scale tensor, so it must be sized for
     * the largest of them, not for qkv. qkv and out_proj need 3*d->IH = 21504 and d->H = 5376, but fc1
     * needs 2*d->FD = 28672 - writing that into a 21504-float buffer overran the heap by 7168 floats
     * (28,672 bytes) on EVERY block. This was invisible until now because the engine had never run
     * an INT8 checkpoint: the fallout is silent corruption of neighbouring allocations, which is
     * exactly what produced cos 0.84-0.87 from weights that are provably correct on disk. */
    const size_t sc_max = (size_t)((2 * d->FD > 3 * d->IH) ? 2 * d->FD : 3 * d->IH);
    float *sc = malloc(sc_max * sizeof(float));
    if (!sc) return -1;

    snprintf(name, 256, "blocks.%d.attn.qkv_proj.weight", bi);
    wubumm_st_t *st_qkv = h3vk2_wload_pick(wl, st, name);
    if (!h3vk2_wload_is_i8(st_qkv, name)) {
        if (gpu_widen) bw->qkv_f16 = (const uint16_t *)wubumm_st_get_raw(st, name, ST_DTYPE_F16);
        if (!bw->qkv_f16 && h3vk2_wload_float_matrix(st, name, bw->qkv, 3 * d->IH, d->H) < 0) return -1;
        if (getenv("H3_SIM_I8") && bw->qkv_f16) {
            uint16_t *sq = sim_i8_roundtrip_f16(bw->qkv_f16, 3 * d->IH, d->H);
            if (sq) bw->qkv_f16 = sq;
        }
        free(tmp); tmp = NULL; free(sc); sc = NULL;
    } else {
    /* The int8 weight read was issued TWICE here (identical call, adjacent lines). Besides doubling
     * the page-cache traffic per block it hides failures: the second call can fail while the first
     * succeeded, so the buffer looks loaded and the error vanishes. One call, checked. */
    double _w0 = wl_now();
    int _rc0 = h3vk2_wload_i8(st_qkv, name, tmp, 3 * wq_bytes);
    g_wl_ms[0] += wl_now() - _w0;
    if (_rc0 < 0) {
        fprintf(stderr, "BLOCKW: qkv int8 load failed for block %d (%s)\n", bi, name);
        return -1;
    }
    if (getenv("H3_DUMP_W0") && bi == 0) {
        long hs = 0, ts = 0;
        const size_t nq = (size_t)3 * wq_bytes;
        for (size_t i = 0; i < 1000; i++) hs += tmp[i];
        for (size_t i = nq - 1000; i < nq; i++) ts += tmp[i];
        fprintf(stderr, "DUMP_TAIL qkv n=%zu head1000=%ld tail1000=%ld last16=%d %d %d %d\n",
                nq, hs, ts, tmp[nq-1], tmp[nq-2], tmp[nq-3], tmp[nq-4]);
    }
    snprintf(name, 256, "blocks.%d.attn.qkv_proj.weight_scale", bi);
    wubumm_st_get_f32_direct(st_qkv, name, sc, 3 * d->IH);
    if (getenv("H3_DUMP_SC") && bi == 0) {
        /* Must run AFTER the scale vector is populated - probing before this call reads
         * uninitialised memory and looks like corruption (it fooled me once already). */
        fprintf(stderr, "DUMP_SC qkv n=%d: first5=%.6f %.6f %.6f %.6f %.6f last5=%.6f %.6f %.6f %.6f %.6f\n",
                3 * d->IH, sc[0], sc[1], sc[2], sc[3], sc[4],
                sc[3*d->IH-1], sc[3*d->IH-2], sc[3*d->IH-3], sc[3*d->IH-4], sc[3*d->IH-5]);
    }
    memcpy(bw->qkv_scale, sc, 3 * d->IH * sizeof(float));
    if (gpu_dequant) {
        bw->qkv_i8 = tmp;
    } else {
        h3vk2_wload_dequant_rows(wl, bw->qkv, (const int8_t *)tmp, sc, 3 * d->IH, d->H);
        if (getenv("H3_DUMP_TMP") && bi == 0) {
        /* FULL checksum of the loaded int8 blob, not just head/tail. The dequantised result varies
         * run to run, which can only come from an input byte that was never written. */
        long long fs = 0;
        const size_t nq2 = (size_t)3 * wq_bytes;
        for (size_t i = 0; i < nq2; i++) fs += (long long)tmp[i];
        fprintf(stderr, "DUMP_TMP qkv n=%zu fullsum=%lld\n", nq2, fs);
    }
    if (getenv("H3_DUMP_IMM") && bi == 0) {
            /* Sum the matrix IMMEDIATELY after dequant. The end-of-function sum disagrees with the
             * file even though the int8 bytes (head and tail) and the scales both verify, so
             * something after this point is overwriting bw->qkv. */
            double im_s = 0.0, im_q = 0.0;
            for (size_t i = 0; i < (size_t)3 * d->IH * d->H; i++) { double v = bw->qkv[i]; im_s += v; im_q += v * v; }
            fprintf(stderr, "DUMP_IMM qkv sum=%.6f sumsq=%.6f\n", im_s, im_q);
        }
        /* H3_DUMP_W0=1: print what the engine actually dequantised for block 0's qkv, plus a
         * checksum, so it can be diffed against the same tensor read straight from the file.
         * The int8 checkpoint produced by tools/quantize_i8_stream.py verifies at cos 0.999953
         * in numpy but yields cos 0.464 through the engine, so the disagreement is in this path. */
        if (getenv("H3_DUMP_W0") && bi == 0) {
            double sum = 0.0, asum = 0.0;
            for (int i = 0; i < 1000; i++) { sum += bw->qkv[i]; asum += fabs(bw->qkv[i]); }
            fprintf(stderr, "DUMP_W0 qkv[0..4] = %.6f %.6f %.6f %.6f %.6f\n",
                    bw->qkv[0], bw->qkv[1], bw->qkv[2], bw->qkv[3], bw->qkv[4]);
            fprintf(stderr, "DUMP_W0 qkv sum1000=%.6f abssum1000=%.6f  scale[0..4]=%.6f %.6f %.6f %.6f %.6f\n",
                    sum, asum, sc[0], sc[1], sc[2], sc[3], sc[4]);
            fprintf(stderr, "DUMP_W0 i8[0..9] = %d %d %d %d %d %d %d %d %d %d\n",
                    ((const int8_t *)tmp)[0], ((const int8_t *)tmp)[1], ((const int8_t *)tmp)[2],
                    ((const int8_t *)tmp)[3], ((const int8_t *)tmp)[4], ((const int8_t *)tmp)[5],
                    ((const int8_t *)tmp)[6], ((const int8_t *)tmp)[7], ((const int8_t *)tmp)[8],
                    ((const int8_t *)tmp)[9]);
        }
    }
    }


    /* Output projection: load INT8, dequantize to FP32 */
    int8_t *tmp_out = malloc(wq_bytes);
    snprintf(name, 256, "blocks.%d.attn.out_proj.weight", bi);
    char kb_o[256]; const char *k_o = pi3_key(name, kb_o, sizeof kb_o);
    if (bi >= 46 && getenv("H3_PI3_NO_FULL46")) k_o = NULL;
    const char *nm_o = k_o ? k_o : name;
    wubumm_st_t *st_out = h3vk2_wload_pick(wl, k_o ? pi3_adapter : st, nm_o);
    if (!h3vk2_wload_is_i8(st_out, nm_o)) {
        if (gpu_widen) bw->out_f16 = (const uint16_t *)wubumm_st_get_raw(st_out, nm_o, ST_DTYPE_F16);
        if (!bw->out_f16 && h3vk2_wload_float_matrix(st_out, nm_o, bw->out, d->H, d->IH) < 0) return -1;
        if (getenv("H3_SIM_I8") && bw->out_f16) {
            uint16_t *so = sim_i8_roundtrip_f16(bw->out_f16, d->H, d->IH);
            if (so) bw->out_f16 = so;
        }
        free(tmp_out); tmp_out = NULL;
    } else {
    { double _t = wl_now(); h3vk2_wload_i8(st_out, nm_o, tmp_out, wq_bytes); g_wl_ms[1] += wl_now() - _t; }
    snprintf(name, 256, "blocks.%d.attn.out_proj.weight_scale", bi);
    { char kb_s[256]; const char *k_s = pi3_key(name, kb_s, sizeof kb_s);
      wubumm_st_get_f32_direct(st_out, k_s ? k_s : name, bw->out_scale, d->H); }
    if (gpu_dequant) bw->out_i8 = tmp_out;
    else { h3vk2_wload_dequant_rows(wl, bw->out, (const int8_t *)tmp_out, bw->out_scale, d->H, d->IH);
        if (getenv("H3_DUMP_W0") && bi == 0) {
            double su = 0, au = 0;
            for (int i = 0; i < 1000; i++) { su += bw->out[i]; au += fabs(bw->out[i]); }
            fprintf(stderr, "DUMP_W0 out[0..4] = %.6f %.6f %.6f %.6f %.6f sum1000=%.6f abssum1000=%.6f scale0=%.6f\n",
                    bw->out[0], bw->out[1], bw->out[2], bw->out[3], bw->out[4], su, au, bw->out_scale[0]);
        } }
    }

    /* Decide once whether this block's FFN int8 weights are needed at all. */
    int i4_skip = 0;
    /* H3_R2X stages weights on its prefetch thread and dereferences them there, so it cannot run
     * with the tensors skipped: force the read (and the pack cache stays warm for later runs). */
    if (getenv("H3_GEMM_I4G") && getenv("H3_I4_CACHE") && !(pi3_adapter && !getenv("H3_PI3_PACK_DIR"))
        && (!getenv("H3_R2X") || getenv("H3_R2X_ALLOW_SKIP"))) {
        const char *cdir = getenv("H3_I4_CACHE");
        const char *ge = getenv("H3_I4G_G");
        unsigned G = ge ? (unsigned)atoi(ge) : 64u;
        if (G >= 32u && (G % 32u) == 0 && (5376u % G) == 0 && (14336u % G) == 0)
            i4_skip = i4_cache_have(cdir, bi, 2 * d->FD, d->H, G) &&
                      i4_cache_have(cdir, bi, d->H, d->FD, G);
        if (i4_skip) bw->fc1_i8 = NULL, bw->fc2_i8 = NULL;
    }
    /* FFN fc1: load INT8, dequantize to FP32 */
    int8_t *tmp_fc1 = malloc(2 * wf_bytes);
    snprintf(name, 256, "blocks.%d.mlp.fc1.weight", bi);
    char kb_1[256]; const char *k_1 = pi3_key(name, kb_1, sizeof kb_1);
    if (bi >= 46 && getenv("H3_PI3_NO_FULL46")) k_1 = NULL;
    const char *nm_1 = k_1 ? k_1 : name;
    wubumm_st_t *st_fc1 = h3vk2_wload_pick(wl, k_1 ? pi3_adapter : st, nm_1);
    if (!h3vk2_wload_is_i8(st_fc1, nm_1)) {
        if (gpu_widen) bw->fc1_f16 = (const uint16_t *)wubumm_st_get_raw(st_fc1, nm_1, ST_DTYPE_F16);
        if (!bw->fc1_f16 && h3vk2_wload_float_matrix(st_fc1, nm_1, bw->fc1, 2 * d->FD, d->H) < 0) return -1;
        /* Adapter fc1 is [up; gate] (diffusers gate_first=False); base is [gate; up].
         * Swap halves when the weights came from the adapter under its alt name. */
        if (!bw->fc1_f16 && k_1 && strcmp(k_1, name)) {
            float *f1 = bw->fc1;
            for (int64_t i = 0; i < (int64_t)d->FD * d->H; i++) { float t = f1[i]; f1[i] = f1[i + (size_t)d->FD * d->H]; f1[i + (size_t)d->FD * d->H] = t; }
        }
        if (getenv("H3_SIM_I8") && bw->fc1_f16) {
            uint16_t *s1 = sim_i8_roundtrip_f16(bw->fc1_f16, 2 * d->FD, d->H);
            if (s1) bw->fc1_f16 = s1;
        }
        free(tmp_fc1); tmp_fc1 = NULL;
    } else {
    if (bw->fc1_i8 == NULL && i4_skip) { /* codes come from H3_I4_CACHE: no int8 read */ }
    else { double _t = wl_now(); h3vk2_wload_i8(st_fc1, nm_1, tmp_fc1, 2 * wf_bytes); g_wl_ms[2] += wl_now() - _t; }
    snprintf(name, 256, "blocks.%d.mlp.fc1.weight_scale", bi);
    { char kb_s[256]; const char *k_s = pi3_key(name, kb_s, sizeof kb_s);
      wubumm_st_get_f32_direct(st_fc1, k_s ? k_s : name, bw->fc1_scale, 2 * d->FD); }
    if (gpu_dequant) bw->fc1_i8 = tmp_fc1;
    else { h3vk2_wload_dequant_rows(wl, bw->fc1, (const int8_t *)tmp_fc1, bw->fc1_scale, 2 * d->FD, d->H);
        if (getenv("H3_DUMP_W0") && bi == 0) {
            double s1 = 0, a1 = 0;
            for (int i = 0; i < 1000; i++) { s1 += bw->fc1[i]; a1 += fabs(bw->fc1[i]); }
            fprintf(stderr, "DUMP_W0 fc1[0..4] = %.6f %.6f %.6f %.6f %.6f sum1000=%.6f abssum1000=%.6f scale0=%.6f\n",
                    bw->fc1[0], bw->fc1[1], bw->fc1[2], bw->fc1[3], bw->fc1[4], s1, a1, bw->fc1_scale[0]);

        } }
    }

    /* FFN fc2: load INT8, dequantize to FP32 */
    int8_t *tmp_fc2 = malloc(wf_bytes);
    snprintf(name, 256, "blocks.%d.mlp.fc2.weight", bi);
    char kb_2[256]; const char *k_2 = pi3_key(name, kb_2, sizeof kb_2);
    if (bi >= 46 && getenv("H3_PI3_NO_FULL46")) k_2 = NULL;
    const char *nm_2 = k_2 ? k_2 : name;
    wubumm_st_t *st_fc2 = h3vk2_wload_pick(wl, k_2 ? pi3_adapter : st, nm_2);
    if (!h3vk2_wload_is_i8(st_fc2, nm_2)) {
        if (gpu_widen) bw->fc2_f16 = (const uint16_t *)wubumm_st_get_raw(st_fc2, nm_2, ST_DTYPE_F16);
        if (!bw->fc2_f16 && h3vk2_wload_float_matrix(st_fc2, nm_2, bw->fc2, d->H, d->FD) < 0) return -1;
        if (getenv("H3_SIM_I8") && bw->fc2_f16) {
            uint16_t *s2 = sim_i8_roundtrip_f16(bw->fc2_f16, d->H, d->FD);
            if (s2) bw->fc2_f16 = s2;
        }
        free(tmp_fc2); tmp_fc2 = NULL;
    } else {
    if (bw->fc2_i8 == NULL && i4_skip) { /* codes come from H3_I4_CACHE: no int8 read */ }
    else { double _t = wl_now(); h3vk2_wload_i8(st_fc2, nm_2, tmp_fc2, wf_bytes); g_wl_ms[3] += wl_now() - _t; }
    if (getenv("H3_WLOAD_DEEP"))
        fprintf(stderr, "WDEEP blk=%d qkv %.1f out %.1f fc1 %.1f fc2 %.1f | copies %.1f ms\n",
                g_wl_blk, g_wl_ms[0], g_wl_ms[1], g_wl_ms[2], g_wl_ms[3],
                g_wl_ms[0] + g_wl_ms[1] + g_wl_ms[2] + g_wl_ms[3]);
    snprintf(name, 256, "blocks.%d.mlp.fc2.weight_scale", bi);
    { char kb_s[256]; const char *k_s = pi3_key(name, kb_s, sizeof kb_s);
      wubumm_st_get_f32_direct(st_fc2, k_s ? k_s : name, bw->fc2_scale, d->H); }
    if (gpu_dequant) bw->fc2_i8 = tmp_fc2;
    else { h3vk2_wload_dequant_rows(wl, bw->fc2, (const int8_t *)tmp_fc2, bw->fc2_scale, d->H, d->FD);
        if (getenv("H3_DUMP_W0") && bi == 0) {
            struct { const char *nm; float *p; size_t n; } mm[4] = {
                { "qkv", bw->qkv, (size_t)3 * d->IH * d->H },
                { "out", bw->out, (size_t)d->H * d->IH },
                { "fc1", bw->fc1, (size_t)2 * d->FD * d->H },
                { "fc2", bw->fc2, (size_t)d->H * d->FD } };
            for (int mi = 0; mi < 4; mi++) {
                double s1 = 0.0, s2 = 0.0;
                for (size_t i = 0; i < mm[mi].n; i++) { double v = mm[mi].p[i]; s1 += v; s2 += v * v; }
                fprintf(stderr, "DUMP_FULL %-4s n=%zu sum=%.6f sumsq=%.6f\n",
                        mm[mi].nm, mm[mi].n, s1, s2);
            }
        }
        if (getenv("H3_DUMP_W0") && bi == 0) {
            double s2 = 0, a2 = 0;
            for (int i = 0; i < 1000; i++) { s2 += bw->fc2[i]; a2 += fabs(bw->fc2[i]); }
            fprintf(stderr, "DUMP_W0 fc2[0..4] = %.6f %.6f %.6f %.6f %.6f sum1000=%.6f abssum1000=%.6f scale0=%.6f\n",
                    bw->fc2[0], bw->fc2[1], bw->fc2[2], bw->fc2[3], bw->fc2[4], s2, a2, bw->fc2_scale[0]);
        } }
    }

    if (i4_skip) { free(tmp_fc1); free(tmp_fc2); bw->fc1_i8 = NULL; bw->fc2_i8 = NULL; tmp_fc1 = NULL; tmp_fc2 = NULL; }
    if (!gpu_dequant) { free(tmp_out); free(tmp_fc1); free(tmp_fc2); }
    (void)0;

    if (pi3_adapter && !i4_skip) {
        /* Fold LoRA into owned f16 copies when widen views exist (borrowed mmap is
         * read-only); fold the f32 arrays in place when there is no f16 view
         * (int8 dequant path). fc1 [up;gate] adapter rows swap to the base
         * [gate;up] layout on the owned copy when the load used the alt key. */
        char lname[256];
        snprintf(lname, sizeof(lname), "blocks.%d.attn.out_proj", bi);
        if (pi3_fold_widen(&bw->out_f16, bw->out, lname, d->H, d->IH, 0, 2u, bw) < 0) return -1;
        snprintf(lname, sizeof(lname), "blocks.%d.mlp.fc1", bi);
        { char wnm[256], kbw[256];
          snprintf(wnm, sizeof(wnm), "blocks.%d.mlp.fc1.weight", bi);
          const char *kw = pi3_key(wnm, kbw, sizeof kbw);
          int swp = (kw && strcmp(kw, wnm)) ? 1 : 0;
          if (pi3_fold_widen(&bw->fc1_f16, bw->fc1, lname, 2*d->FD, d->H, swp, 4u, bw) < 0) return -1; }
        snprintf(lname, sizeof(lname), "blocks.%d.mlp.fc2", bi);
        if (pi3_fold_widen(&bw->fc2_f16, bw->fc2, lname, d->H, d->FD, 0, 8u, bw) < 0) return -1;
    }

    snprintf(name, 256, "blocks.%d.adaln_proj.linear.weight", bi);
    /* AdaLN dtype is checkpoint-dependent: our merged pi-2step checkpoint stores adaln_proj as F16,
     * while the FL2VA base stores it as F32. The old code read it unconditionally as F16, so on
     * FL2VA it turned F32 bytes into halves -> NaN modulation -> access violation in block 0
     * (measured 2026-11-29: "refiner out rms=-nan(ind)" then rc=3221225477).
     * wubumm_st_get_f32 dispatches on the dtype declared in the safetensors header, so both load. */
    {
        int64_t an = 0;
        float *aw0 = wubumm_st_get_f32(st, name, &an);
        if (aw0 && an == (int64_t)d->ADALN_SZ * d->TE)
            memcpy(bw->adaln_w, aw0, (size_t)an * sizeof(float));
        else
            fprintf(stderr, "WARN: failed to load %s (got %lld want %lld)\n",
                    name, (long long)an, (long long)((int64_t)d->ADALN_SZ * d->TE));
        free(aw0);
    }

    snprintf(name, 256, "blocks.%d.adaln_proj.linear.bias", bi);
    {
        int64_t bn = 0;
        float *ab0 = wubumm_st_get_f32(st, name, &bn);
        if (ab0 && bn == (int64_t)d->ADALN_SZ)
            memcpy(bw->adaln_b, ab0, (size_t)bn * sizeof(float));
        else
            fprintf(stderr, "WARN: failed to load %s (got %lld want %lld)\n",
                    name, (long long)bn, (long long)d->ADALN_SZ);
        free(ab0);
    }

    /* pi-H3 overrides every block's AdaLN projection (rank-8 table) and the
     * bias for blocks 46-49. This has to run AFTER the base load or the base
     * table silently wins. */
    if (pi3_adapter) {
        char lname[256];
        snprintf(lname, sizeof(lname), "blocks.%d.adaln_proj.linear.weight", bi);
        int64_t acnt = 0;
        char kb2[256];
        const char *kaw = pi3_key(lname, kb2, sizeof(kb2));
        float *aw = kaw ? wubumm_st_get_f32(pi3_adapter, kaw, &acnt) : NULL;
        if (aw && acnt == (int64_t)d->ADALN_SZ * d->TE)
            memcpy(bw->adaln_w, aw, (size_t)d->ADALN_SZ * d->TE * sizeof(float));
        else fprintf(stderr, "WARN: pi3 AdaLN weight missing for block %d\n", bi);
        free(aw);
        snprintf(lname, sizeof(lname), "blocks.%d.adaln_proj.linear.bias", bi);
        char kb3[256];
        const char *kab = pi3_key(lname, kb3, sizeof(kb3));
        if (kab) {
            int64_t bcnt = 0;
            float *ab = wubumm_st_get_f32(pi3_adapter, kab, &bcnt);
            if (ab && bcnt == (int64_t)d->ADALN_SZ) memcpy(bw->adaln_b, ab, (size_t)d->ADALN_SZ * sizeof(float));
            else fprintf(stderr, "WARN: pi3 AdaLN bias shape %lld for block %d\n", (long long)bcnt, bi);
            free(ab);
        }
    }

    snprintf(name, 256, "blocks.%d.norm1.weight", bi);
    if (wubumm_st_get_bf16_as_f32(st, name, bw->norm1, d->H) < 0)
        fprintf(stderr, "WARN: failed to load %s\n", name);

    snprintf(name, 256, "blocks.%d.norm2.weight", bi);
    if (wubumm_st_get_bf16_as_f32(st, name, bw->norm2, d->H) < 0)
        fprintf(stderr, "WARN: failed to load %s\n", name);
    snprintf(name, 256, "blocks.%d.attn.q_norm.weight", bi);
    if (wubumm_st_get_bf16_as_f32(st, name, bw->norm_q, d->HDIM) < 0)
        fprintf(stderr, "WARN: failed to load %s\n", name);
    snprintf(name, 256, "blocks.%d.attn.k_norm.weight", bi);
    if (wubumm_st_get_bf16_as_f32(st, name, bw->norm_k, d->HDIM) < 0)
        fprintf(stderr, "WARN: failed to load %s\n", name);

    /* Ownership: when gpu_dequant is set, bw->qkv_i8 took the tmp allocation (line ~89) and
     * h3vk2_blockw_free() releases it. Freeing it here left bw->qkv_i8 dangling, so every upload
     * copied freed heap -- a use-after-free that happened to survive on the release CRT (freed pages
     * stayed readable) and faulted on the debug heap, and a double-free when blockw_free ran. It is
     * also a silent corruption risk in release: the block could be reallocated under the copy. */
    if (bw->qkv_i8 != (const int8_t *)tmp) free(tmp);
    free(sc);
    return 0;
}

void h3vk2_blockw_free(BlockWeights *bw) {
    free(bw->qkv); free(bw->out); free(bw->fc1); free(bw->fc2);
    if (bw->lora_owned_mask & 1u) free((void *)bw->qkv_f16);
    if (bw->lora_owned_mask & 2u) free((void *)bw->out_f16);
    if (bw->lora_owned_mask & 4u) free((void *)bw->fc1_f16);
    if (bw->lora_owned_mask & 8u) free((void *)bw->fc2_f16);
    free(bw->qkv_scale); free(bw->out_scale);
    free(bw->fc1_scale); free(bw->fc2_scale);
    free(bw->adaln_w); free(bw->adaln_b);
    free(bw->norm1); free(bw->norm2);
    free(bw->norm_q); free(bw->norm_k);
    free(bw->qkv_i8); free(bw->out_i8); free(bw->fc1_i8); free(bw->fc2_i8);
}
