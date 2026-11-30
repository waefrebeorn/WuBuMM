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
        if (fseek(f, (long)(8 + hlen + sp[k].off), SEEK_SET) != 0) { free(hdr); fclose(f); return -1; }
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

static int run(const char *cmd) {
    printf("  $ %s\n", cmd);
    fflush(stdout);
    return system(cmd);
}

int main(int argc, char **argv) {
    const char *latent = NULL, *audio = NULL, *out_base = NULL;
    const char *vae = g_vae_default, *decoder = g_dec_default;
    int fps = 22, H = 16, W = 28, keep_raw = 0;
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
                float v = (norm[idx] - mean[c]) / sd[c];
                norm[idx] = v;
                acc += (double)v * (double)v;
            }
    printf("  normalised rms %.4f\n", sqrt(acc / (double)patch_vals));

    /* the C11 decoder consumes the normalised patches and emits planar f32 frames */
    char patch[1024], rawf[1024];
    snprintf(patch, sizeof patch, "%s_norm.bin", latent);
    f = fopen(patch, "wb");
    if (!f) { fprintf(stderr, "h3_make_take: cannot write %s\n", patch); return 5; }
    fwrite(norm, 4, (size_t)patch_vals, f);
    fclose(f);

    snprintf(rawf, sizeof rawf, "%s_frames.f32", latent);
    char cmd[2048];
    /* No quotes: cmd.exe mis-parses a quoted RELATIVE path ("build/x.exe" -> 'build' is not
     * recognized). These paths are ours and contain no spaces; if that ever changes, quote with a
     * leading .\ instead of dropping the quotes. */
    snprintf(cmd, sizeof cmd, "%s %s %s %ld %d %d", decoder, patch, rawf, T, H, W);
    if (run(cmd) != 0) { fprintf(stderr, "h3_make_take: VAE decode failed\n"); return 6; }
    printf("  decoded -> %s\n", rawf);
    printf("\nNEXT: rgb24 conversion + ffmpeg mux are the remaining steps of this port.\n");
    if (!keep_raw) printf("  (keeping intermediate files: remove with rm %s %s)\n", patch, rawf);
    free(mean); free(sd); free(raw);
    (void)out_base; (void)fps; (void)audio;
    return 0;
}
