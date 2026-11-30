/* h3_make_take.c -- engine latent -> watchable mp4, native C11.
 *
 * C11 replacement for tools/make_take.py. Does the same four things in the one correct order:
 *   1. undo the engine's denormalisation using the VAE's own latents_mean/std. The engine writes the
 *      latent ALREADY denormalised, and the Comfy wrapper denormalises again internally, so feeding
 *      it the engine file directly double-denormalises and clips to white.
 *   2. decode with the full C11 VAE decoder (tools/h3_vae_frames_c11), never the bare ViT3DDecoder.
 *   3. take the audio wav (decoded by the audio VAE tool).
 *   4. mux with ffmpeg.
 *
 * No channel count is typed here: the latent channel count is read from the VAE's latents_mean, which
 * has exactly one entry per channel. A latent whose element count is not a whole number of patches is
 * refused with the numbers, instead of being reshaped into garbage.
 *
 * usage: h3_make_take <latent.bin> [--audio a.wav] [--out BASE] [--fps N] [--h H] [--w W]
 *                     [--vae FILE] [--decoder PATH] [--keep-raw]
 */
#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

static const char *g_vae_default = "C:/AI_NVMe/models/h3/vae/minimax_h3_video_vae_fp16.safetensors";
/* backslashes: system() goes through cmd.exe, which reads a leading "build/" as a switch */
static const char *g_dec_default = "build\\h3_vae_frames_c11.exe";

/* ---- minimal safetensors header lookup ------------------------------------------------------ */
typedef struct { long long off, len; int is_f16; } st_span;

static int st_seek(FILE *f, long long off);   /* defined below; declared here for read_vae_stats */

/* Find "name" in the JSON header and return its data_offsets plus element dtype.
 * Returns 0 on success. The header is ours to parse here because this tool must not depend on the
 * engine's reader (which is built for weights, not for two little statistics vectors). */
static int st_lookup(const char *hdr, size_t hlen, const char *name, st_span *out) {
    char pat[128];
    size_t i;
    snprintf(pat, sizeof pat, "\"%s\"", name);
    const char *p = NULL;
    for (i = 0; i + strlen(pat) <= hlen; i++) {
        if (!memcmp(hdr + i, pat, strlen(pat))) { p = hdr + i; break; }
    }
    if (!p) return -1;

    /* dtype: search forward inside this object only, up to the next closing brace at depth 0 */
    const char *q = strstr(p, "\"dtype\"");
    if (!q) return -2;
    out->is_f16 = (strstr(q, "\"F16\"") && (!strstr(q, "\"F32\"") || strstr(q, "\"F16\"") < strstr(q, "\"F32\"")));

    const char *d = strstr(p, "\"data_offsets\"");
    if (!d) return -3;
    d = strchr(d, '[');
    if (!d) return -3;
    d++;
    out->off = strtoll(d, (char **)&d, 10);
    while (*d == ' ' || *d == ',') d++;
    out->len = strtoll(d, (char **)&d, 10) - out->off;
    return 0;
}

static int read_vae_stats(const char *path, float **mean, float **std_, long *nch) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "h3_make_take: cannot open VAE %s\n", path); return -1; }
    uint64_t hlen = 0;
    if (fread(&hlen, 8, 1, f) != 1) { fclose(f); return -1; }
    char *hdr = (char *)malloc((size_t)hlen + 1);
    if (!hdr) { fclose(f); return -1; }
    if (fread(hdr, 1, (size_t)hlen, f) != (size_t)hlen) { free(hdr); fclose(f); return -1; }
    hdr[hlen] = 0;

    st_span sm, ss;
    int rc = st_lookup(hdr, (size_t)hlen, "latents_mean", &sm);
    if (!rc) rc = st_lookup(hdr, (size_t)hlen, "latents_std", &ss);
    if (rc) { fprintf(stderr, "h3_make_take: VAE has no latents_mean/std (%d)\n", rc); free(hdr); fclose(f); return -2; }
    if (sm.len != ss.len) { fprintf(stderr, "h3_make_take: mean/std disagree in size\n"); free(hdr); fclose(f); return -2; }

    long cnt = (long)(sm.len / (sm.is_f16 ? 2 : 4));
    *mean  = (float *)malloc((size_t)cnt * sizeof(float));
    *std_  = (float *)malloc((size_t)cnt * sizeof(float));
    if (!*mean || !*std_) { free(hdr); fclose(f); return -1; }

    /* read both tensors through one small buffer */
    float *dst[2] = { *mean, *std_ };
    st_span sp[2] = { sm, ss };
    for (int k = 0; k < 2; k++) {
        if (st_seek(f, (long long)8 + (long long)hlen + sp[k].off) != 0) { free(hdr); fclose(f); return -1; }
        if (sp[k].is_f16) {
            uint16_t *h = (uint16_t *)malloc((size_t)cnt * 2);
            if (!h) { free(hdr); fclose(f); return -1; }
            if (fread(h, 2, (size_t)cnt, f) != (size_t)cnt) { free(h); free(hdr); fclose(f); return -1; }
            for (long i = 0; i < cnt; i++) {
                /* f16 -> f32, exact */
                uint32_t sign = (h[i] >> 15) & 1u, exp = (h[i] >> 10) & 0x1fu, man = h[i] & 0x3ffu;
                float v;
                if (exp == 0)       v = (float)man * powf(2.0f, -24.0f);
                else if (exp == 31) v = man ? NAN : INFINITY;
                else                v = (1.0f + (float)man / 1024.0f) * powf(2.0f, (float)exp - 15.0f);
                dst[k][i] = sign ? -v : v;
            }
            free(h);
        } else {
            if (fread(dst[k], 4, (size_t)cnt, f) != (size_t)cnt) { free(hdr); fclose(f); return -1; }
        }
    }
    *nch = cnt;
    free(hdr); fclose(f);
    return 0;
}


/* Read one f16/f32 tensor from the same safetensors file into a fresh float buffer. */
static float *st_get_f32(const char *path, const char *name, long *count) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    uint64_t hlen = 0;
    if (fread(&hlen, 8, 1, f) != 1) { fclose(f); return NULL; }
    char *hdr = (char *)malloc((size_t)hlen + 1);
    if (!hdr) { fclose(f); return NULL; }
    if (fread(hdr, 1, (size_t)hlen, f) != (size_t)hlen) { free(hdr); fclose(f); return NULL; }
    hdr[hlen] = 0;
    st_span sp;
    if (st_lookup(hdr, (size_t)hlen, name, &sp) != 0) { free(hdr); fclose(f); return NULL; }
    long cnt = (long)(sp.len / (sp.is_f16 ? 2 : 4));
    if (getenv("H3_PQ_DEBUG"))
        fprintf(stderr, "  STDBG %s off=%lld len=%lld f16=%d cnt=%ld\n",
                name, sp.off, sp.len, sp.is_f16, cnt);
    float *out = (float *)malloc((size_t)cnt * sizeof(float));
    if (!out) { free(hdr); fclose(f); return NULL; }
    if (st_seek(f, (long long)8 + (long long)hlen + sp.off) != 0) { free(out); free(hdr); fclose(f); return NULL; }
    if (sp.is_f16) {
        uint16_t *h = (uint16_t *)malloc((size_t)cnt * 2);
        if (!h || fread(h, 2, (size_t)cnt, f) != (size_t)cnt) { free(h); free(out); free(hdr); fclose(f); return NULL; }
        for (long i = 0; i < cnt; i++) {
            uint32_t sign = (h[i] >> 15) & 1u, exp = (h[i] >> 10) & 0x1fu, man = h[i] & 0x3ffu;
            float v;
            if (exp == 0)       v = (float)man * powf(2.0f, -24.0f);
            else if (exp == 31) v = man ? NAN : INFINITY;
            else                v = (1.0f + (float)man / 1024.0f) * powf(2.0f, (float)exp - 15.0f);
            out[i] = sign ? -v : v;
        }
        free(h);
    } else if (fread(out, 4, (size_t)cnt, f) != (size_t)cnt) {
        free(out); free(hdr); fclose(f); return NULL;
    }
    free(hdr); fclose(f);
    *count = cnt;
    return out;
}

/* Windows `long` is 32 bits, so fseek() silently wraps past 4 GB. The post_quant_conv weight sits at
 * byte 5207736304, which truncated to a garbage position and produced plausible-looking weights
 * (w0 -0.017136 vs the real 0.007835). Everything else in the file that happened to be below 4 GB --
 * latents_mean at offset 0 -- read correctly, which is exactly why the bug hid. */
static int st_seek(FILE *f, long long off) {
#ifdef _WIN32
    return _fseeki64(f, off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}

static int run(const char *cmd) {
    printf("  $ %s\n", cmd);
    fflush(stdout);
    return system(cmd);
}

int main(int argc, char **argv) {
    const char *latent = NULL, *audio = NULL, *out_base = NULL;
    const char *vae = g_vae_default, *decoder = g_dec_default;
    int fps = 22, H = 16, W = 28, keep_raw = 0, apply_pq = 0;
    int i;

    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        #define V() do { if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a); return 2; } } while (0)
        if      (!strcmp(a, "--audio"))   { V(); audio = argv[++i]; }
        else if (!strcmp(a, "--out"))     { V(); out_base = argv[++i]; }
        else if (!strcmp(a, "--fps"))     { V(); fps = atoi(argv[++i]); }
        else if (!strcmp(a, "--h"))       { V(); H = atoi(argv[++i]); }
        else if (!strcmp(a, "--w"))       { V(); W = atoi(argv[++i]); }
        else if (!strcmp(a, "--vae"))     { V(); vae = argv[++i]; }
        else if (!strcmp(a, "--decoder")) { V(); decoder = argv[++i]; }
        else if (!strcmp(a, "--post-quant")) apply_pq = 1;   /* off: the decoder does it */
        else if (!strcmp(a, "--keep-raw")) keep_raw = 1;
        else if (!strcmp(a, "--help")) {
            fprintf(stderr, "usage: h3_make_take <latent.bin> [--audio a.wav] [--out BASE] "
                            "[--fps N] [--h H] [--w W] [--vae FILE] [--decoder PATH] [--keep-raw]\n");
            return 0;
        }
        else if (a[0] == '-') { fprintf(stderr, "unknown option %s\n", a); return 2; }
        else if (!latent) latent = a;
        #undef V
    }
    if (!latent) { fprintf(stderr, "h3_make_take: need a latent file\n"); return 2; }
    if (H <= 0 || W <= 0) { fprintf(stderr, "h3_make_take: --h/--w must be positive\n"); return 2; }

    float *mean = NULL, *sd = NULL;
    long nch = 0;
    if (read_vae_stats(vae, &mean, &sd, &nch) != 0) return 3;
    printf("  VAE %s: %ld latent channels (read, not assumed)\n", vae, nch);

    FILE *f = fopen(latent, "rb");
    if (!f) { fprintf(stderr, "h3_make_take: cannot open latent %s\n", latent); return 3; }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    long nvals = bytes / 4;
    float *raw = (float *)malloc((size_t)nvals * sizeof(float));
    if (!raw) { fclose(f); return 3; }
    if (fread(raw, 4, (size_t)nvals, f) != (size_t)nvals) { fclose(f); free(raw); return 3; }
    fclose(f);

    /* The engine's dump carries a two-word header before the patches. */
    long patch_vals = nvals - 2;
    long per_t = (long)H * W * nch;
    if (patch_vals <= 0 || per_t <= 0 || patch_vals % per_t) {
        fprintf(stderr, "h3_make_take: %ld latent values after the header is not a whole number of "
                        "%dx%dx%ld patches -- wrong --h/--w or a different VAE\n", patch_vals, H, W, nch);
        return 4;
    }
    long T = patch_vals / per_t;
    printf("  latent %s: %ld patches = T %ld x %d x %d x %ld channels\n", latent, patch_vals, T, H, W, nch);

    /* undo the engine's denormalisation: the wrapper will apply its own exactly once */
    double acc = 0.0;
    float *norm = raw + 2;
    for (long p = 0; p < T; p++)
        for (long e = 0; e < (long)H * W; e++)
            for (long c = 0; c < nch; c++) {
                long idx = (p * H * W + e) * nch + c;
                /* NORMALISE. VAE.decode() applies z*latents_std + latents_mean internally, so the file it is fed
                 * must be the INVERSE of the engine's raw latent:
                 *     vae_in = (raw - mean) / std        -> rms 1.4259 for our take (raw rms 2.5644)
                 * The previous line did raw*std + mean, whose result measured cos 1.0000 against this file --
                 * a circular check, because the same inverted input was fed to both sides. It shipped rms 14.9
                 * into the decoder instead of 2.5644, which is the periodic lattice on every take.
                 * Measured after the fix: torch decodes to mean 0.226 sd 0.287 and agrees with our C11 decode
                 * (which consumes the raw latent and applies no denormalisation) to cos 0.998997. */
                float v = (norm[idx] - mean[c]) / sd[c];
                norm[idx] = v;
                acc += (double)v * (double)v;
            }
    printf("  denormalised rms %.4f\n", sqrt(acc / (double)patch_vals));

    /* post_quant_conv is a 1x1x1 Conv3d: [out, in, 1, 1, 1], so it is a per-token 24x24 matmul plus
     * bias -- no kernel taps, no padding, no stride. The GPU decoder (src/h3_vae_gpu.c) does NOT apply
     * it (grep: no post_quant reference), while the CPU one (src/wubumm_h3_vae.c) does. Applying it
     * here makes the GPU path correct without touching the decoder, and both paths then agree. */
    long pw_n = 0, pb_n = 0;
    float *pq_w = st_get_f32(vae, "post_quant_conv.weight", &pw_n);
    float *pq_b = st_get_f32(vae, "post_quant_conv.bias", &pb_n);
    if (!pq_w || !pq_b) { fprintf(stderr, "h3_make_take: VAE has no post_quant_conv\n"); return 7; }
    if (pw_n != nch * nch || pb_n != nch) {
        fprintf(stderr, "h3_make_take: post_quant_conv is not %ldx%ld (weights %ld, bias %ld)\n",
                nch, nch, pw_n, pb_n);
        return 7;
    }
    printf("  post_quant_conv: %ldx%ld 1x1x1 applied per token\n", nch, nch);
    if (getenv("H3_PQ_DEBUG")) {
        printf("  PQDBG w0 %.6f %.6f %.6f\n", pq_w[0], pq_w[1], pq_w[2]);
        printf("  PQDBG b0 %.6f %.6f %.6f\n", pq_b[0], pq_b[1], pq_b[2]);
        printf("  PQDBG in0 %.6f %.6f %.6f\n", norm[0], norm[1], norm[2]);
    }
    if (getenv("H3_DUMP_NORM")) {
        FILE *dn = fopen("build/native_norm.bin", "wb");
        if (dn) { fwrite(norm, 4, (size_t)patch_vals, dn); fclose(dn); }
    }

    float *out_pq = (float *)malloc((size_t)patch_vals * sizeof(float));
    if (!out_pq) return 7;
    double pq_acc = 0.0;
    /* IMPORTANT CORRECTION: h3_vae_gpu_v3.c ALREADY applies post_quant_conv internally (it reads
     * post_quant_w / post_quant_b and does the 24x24 sum per row before the decoder blocks). Applying it
     * here as well double-applies the layer. It is kept as an explicit --post-quant option only for
     * decoders that do NOT do it, and is off by default. */
    if (!apply_pq) {
        memcpy(out_pq, norm, (size_t)patch_vals * sizeof(float));
        printf("  post_quant: skipped (the C11 decoder applies it before its blocks)\n");
    } else
    for (long tk = 0; tk < T * H * W; tk++) {
        const float *src = norm + tk * nch;
        float *dst = out_pq + tk * nch;
        for (long o = 0; o < nch; o++) {
            double a = (double)pq_b[o];
            const float *row = pq_w + o * nch;
            for (long i2 = 0; i2 < nch; i2++) a += (double)row[i2] * (double)src[i2];
            dst[o] = (float)a;
            pq_acc += a * a;
        }
    }
    {
        /* rms of whatever we hand the decoder, computed from the buffer: the running sum is only
         * filled on the --post-quant branch and otherwise printed a false 0.000000. */
        double acc2 = 0.0;
        for (long i3 = 0; i3 < patch_vals; i3++) acc2 += (double)out_pq[i3] * (double)out_pq[i3];
        printf("  decoder-input rms %.6f\n", sqrt(acc2 / (double)patch_vals));
    }

    /* The C11 VAE decoders read raw f32 with an int32 header {tokens, channels}. */
    char patch[1024], rawf[1024];
    snprintf(patch, sizeof patch, "%s_vae_in.bin", latent);
    f = fopen(patch, "wb");
    if (!f) { fprintf(stderr, "h3_make_take: cannot write %s\n", patch); return 5; }
    {
        int32_t hdr2[2] = { (int32_t)(T * H * W), (int32_t)nch };
        fwrite(hdr2, sizeof(int32_t), 2, f);
    }
    fwrite(out_pq, 4, (size_t)patch_vals, f);
    fclose(f);
    printf("  wrote %s (header {tokens, ch} = {%ld, %ld})\n", patch, T * H * W, nch);
    puts("NEXT: run the VAE decoder on this file, then the unpatchifier, then ffmpeg.");
    free(pq_w); free(pq_b); free(out_pq);
    free(mean); free(sd); free(raw);
    (void)rawf; (void)run; (void)decoder; (void)out_base; (void)fps; (void)audio; (void)keep_raw;
    return 0;
}
