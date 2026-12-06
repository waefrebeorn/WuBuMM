/* tools/fold_pi_adapter.c — fold a pi-H3 few-step adapter into an exported weight dir.
 *
 * WHY THIS EXISTS
 * The pi-H3 2-step adapter is not just a pixel head. It also carries the distillation of the denoiser:
 *   - blocks 0..45 : LoRA A/B (rank 64, F16) on attn.out_proj, mlp.fc1, mlp.fc2
 *   - blocks 46..49: FULL int8 replacements for the same three linears
 *   - all 50 blocks: adaln_proj.linear (F16) full replacement
 * Sampling the un-distilled base checkpoint on a 2-step schedule produces incoherent latents, which the
 * DWD head then renders as per-token noise that looks like a tile mosaic. (Model card: "applies the
 * adapter's full-weight replacements and its LoRA at strength 1.0".)
 *
 * ROTATION CONTRACT (ComfyUI-piFlow/tools/convert_minimax_h3_adapter_int8_convrot.py)
 *   - non-LoRA weights are quantised WITH convrot=True, so on-disk int8 rows are R(W) rows.
 *   - "LoRA tensors are never quantized" and are not rotated.
 * So the delta must be rotated before it can be added to the stored rows:
 *     W_rot_new = W_rot_base + B @ R(A)          (R acts on input channels, i.e. A's columns)
 * then each row is requantised: scale = max|row|/127.
 * No alpha tensor ships, so the LoRA scale is alpha/rank = 1.0.
 *
 * NOT REPLACED BY THE ADAPTER: qkv_proj. q/k/v keep coming from the base export.
 *
 * The base directory must already be copied to the output directory (cp -a) first; this tool rewrites
 * only the files the adapter changes.
 *
 * Build: cc -std=c11 -O3 -mavx2 -mfma -Isrc tools/fold_pi_adapter.c src/wubumm_safetensors.c \
 *            src/wubumm_convrot.c -lm -o build/fold_pi_adapter.exe
 * Usage: fold_pi_adapter <adapter.safetensors> <out_dir> [blocks]
 */
#include "wubumm_safetensors.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubumm_h3_convrot.h"

#define HIDDEN 5376
#define INNER  7168
#define FD     14336
#define RANK   64
#define CHUNK  512

typedef struct { int rows, cols; const char *suffix; int split; } layer_t;

static int write_file(const char *path, const void *data, size_t bytes)
{
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return -1; }
    const size_t n = fwrite(data, 1, bytes, f);
    fclose(f);
    return (n == bytes) ? 0 : -1;
}

static void path_for(char *out, size_t cap, const char *dir, int b, const char *sfx, const char *ext)
{
    snprintf(out, cap, "%s/block_%d_%s.%s", dir, b, sfx, ext);
}

/* copy an adapter int8 matrix (+scale) straight over the base files */
static int copy_i8(wubumm_st_t *st, const char *dir, int b, const char *tname, const layer_t *L)
{
    const int8_t *w = (const int8_t *)wubumm_st_get_raw(st, tname, ST_DTYPE_I8);
    if (!w) { fprintf(stderr, "FAIL i8 %s\n", tname); return -1; }
    /* the scale lives at "<layer>.weight_scale": the ".weight" suffix grows to ".weight_scale" */
    char sn[340];
    snprintf(sn, sizeof sn, "%s", tname);
    char *dotw = strstr(sn, ".weight");
    if (dotw) snprintf(dotw, sizeof sn - (size_t)(dotw - sn), ".weight_scale");
    float *sc = malloc((size_t)L->rows * sizeof(float));
    if (!sc || wubumm_st_get_f32_direct(st, sn, sc, (size_t)L->rows) != 0) {
        fprintf(stderr, "FAIL scale %s\n", sn);
        free(sc);
        return -1;
    }
    char p[620];
    if (!L->split) {
        path_for(p, sizeof p, dir, b, L->suffix, "i8");
        if (write_file(p, w, (size_t)L->rows * L->cols)) { free(sc); return -1; }
        path_for(p, sizeof p, dir, b, L->suffix, "scale");
        if (write_file(p, sc, (size_t)L->rows * sizeof(float))) { free(sc); return -1; }
    } else {                                    /* fc1: first half -> ff1, second half -> ffg */
        const int half = L->rows / 2;
        static const char *sfx2[2] = { "ff1", "ffg" };
        for (int k = 0; k < 2; k++) {
            path_for(p, sizeof p, dir, b, sfx2[k], "i8");
            if (write_file(p, w + (size_t)k * half * L->cols, (size_t)half * L->cols)) { free(sc); return -1; }
            path_for(p, sizeof p, dir, b, sfx2[k], "scale");
            if (write_file(p, sc + (size_t)k * half, (size_t)half * sizeof(float))) { free(sc); return -1; }
        }
    }
    free(sc);
    return 0;
}

/* read/write one chunk of a stored int8 matrix half */
static int load_chunk(const char *dir, int b, const char *sfx, int base, int n, int cols,
                      int8_t *q, float *sc)
{
    char p[620];
    path_for(p, sizeof p, dir, b, sfx, "i8");
    FILE *fi = fopen(p, "rb");
    if (!fi) { perror(p); return -1; }
    if (fseek(fi, (long)((size_t)base * cols), SEEK_SET) || fread(q, 1, (size_t)n * cols, fi) != (size_t)n * cols) {
        fclose(fi); return -1;
    }
    fclose(fi);
    path_for(p, sizeof p, dir, b, sfx, "scale");
    FILE *fs = fopen(p, "rb");
    if (!fs) { perror(p); return -1; }
    if (fseek(fs, (long)((size_t)base * sizeof(float)), SEEK_SET) || fread(sc, sizeof(float), (size_t)n, fs) != (size_t)n) {
        fclose(fs); return -1;
    }
    fclose(fs);
    return 0;
}

static int store_chunk(const char *dir, int b, const char *sfx, int base, int n, int cols,
                       const int8_t *q, const float *sc)
{
    char p[620];
    path_for(p, sizeof p, dir, b, sfx, "i8");
    FILE *fo = fopen(p, "r+b");
    if (!fo) { perror(p); return -1; }
    if (fseek(fo, (long)((size_t)base * cols), SEEK_SET) || fwrite(q, 1, (size_t)n * cols, fo) != (size_t)n * cols) {
        fclose(fo); return -1;
    }
    fclose(fo);
    path_for(p, sizeof p, dir, b, sfx, "scale");
    fo = fopen(p, "r+b");
    if (!fo) { perror(p); return -1; }
    if (fseek(fo, (long)((size_t)base * sizeof(float)), SEEK_SET) || fwrite(sc, sizeof(float), (size_t)n, fo) != (size_t)n) {
        fclose(fo); return -1;
    }
    fclose(fo);
    return 0;
}

/* fold B @ R(A) into the stored rows and requantise */
static int apply_lora(wubumm_st_t *st, const char *dir, int b, const char *lname, const layer_t *L)
{
    char nm[340];
    float *A = malloc((size_t)RANK * L->cols * sizeof(float));
    float *B = malloc((size_t)L->rows * RANK * sizeof(float));
    float *Ar = malloc((size_t)RANK * L->cols * sizeof(float));
    if (!A || !B || !Ar) { fprintf(stderr, "OOM lora b%d\n", b); free(A); free(B); free(Ar); return -1; }

    snprintf(nm, sizeof nm, "%s.lora_A.weight", lname);
    if (wubumm_st_get_f16_as_f32(st, nm, A, (size_t)RANK * L->cols) != 0) { fprintf(stderr, "FAIL %s\n", nm); goto fail; }
    snprintf(nm, sizeof nm, "%s.lora_B.weight", lname);
    if (wubumm_st_get_f16_as_f32(st, nm, B, (size_t)L->rows * RANK) != 0) { fprintf(stderr, "FAIL %s\n", nm); goto fail; }

    /* FOLD_NO_ROT=1 folds the delta WITHOUT rotating A. The rotation contract comes from the converter
     * (non-LoRA weights are quantised with convrot=True, LoRA is "never quantized"), which implies the
     * stored base rows are R(W) and the delta must be R(BA) -- but that is an inference about the
     * exporter, not something measured here. The A/B decides it empirically. */
    const int no_rot = getenv("FOLD_NO_ROT") != NULL;
    for (int k = 0; k < RANK; k++)
        if (no_rot) {
            memcpy(Ar + (size_t)k * L->cols, A + (size_t)k * L->cols, (size_t)L->cols * sizeof(float));
        } else if (wubumm_h3_convrot_rotate_into(A + (size_t)k * L->cols, Ar + (size_t)k * L->cols, (size_t)L->cols) != 0) {
            fprintf(stderr, "FAIL rotate A b%d cols %d\n", b, L->cols);
            goto fail;
        }

    int8_t *q  = malloc((size_t)CHUNK * L->cols);
    float  *sc = malloc((size_t)CHUNK * sizeof(float));
    float  *row = malloc((size_t)L->cols * sizeof(float));
    int8_t *qn = malloc((size_t)CHUNK * L->cols);
    float  *scn = malloc((size_t)CHUNK * sizeof(float));
    if (!q || !sc || !row || !qn || !scn) { free(q); free(sc); free(row); free(qn); free(scn); goto fail; }

    const int halves = L->split ? 2 : 1;
    const int rows_per_half = L->rows / halves;
    for (int half = 0; half < halves; half++) {
        const int row0 = half * rows_per_half;
        const char *sfx = L->split ? (half == 0 ? "ff1" : "ffg") : L->suffix;
        for (int base = 0; base < rows_per_half; base += CHUNK) {
            const int n = (rows_per_half - base < CHUNK) ? (rows_per_half - base) : CHUNK;
            if (load_chunk(dir, b, sfx, base, n, L->cols, q, sc) != 0) {
                free(q); free(sc); free(row); free(qn); free(scn); goto fail;
            }
            for (int i = 0; i < n; i++) {
                const int gi = row0 + base + i;
                const float *brow = B + (size_t)gi * RANK;
                memset(row, 0, (size_t)L->cols * sizeof(float));
                for (int k = 0; k < RANK; k++) {
                    const float a = brow[k];
                    if (a == 0.0f) continue;
                    const float *arow = Ar + (size_t)k * L->cols;
                    for (int j = 0; j < L->cols; j++) row[j] += a * arow[j];
                }
                const int8_t *qi = q + (size_t)i * L->cols;
                float amax = 0.0f;
                for (int j = 0; j < L->cols; j++) {
                    const float v = (float)qi[j] * sc[i] + row[j];
                    row[j] = v;
                    const float av = fabsf(v);
                    if (av > amax) amax = av;
                }
                const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
                int8_t *qo = qn + (size_t)i * L->cols;
                for (int j = 0; j < L->cols; j++) {
                    float v = row[j] / s;
                    v = v > 127.0f ? 127.0f : (v < -127.0f ? -127.0f : v);
                    qo[j] = (int8_t)lrintf(v);
                }
                scn[i] = s;
            }
            if (store_chunk(dir, b, sfx, base, n, L->cols, qn, scn) != 0) {
                free(q); free(sc); free(row); free(qn); free(scn); goto fail;
            }
        }
    }
    free(q); free(sc); free(row); free(qn); free(scn);
    free(A); free(B); free(Ar);
    return 0;

fail:
    free(A); free(B); free(Ar);
    return -1;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s <adapter.safetensors> <out_dir> [blocks]\n", argv[0]);
        return 1;
    }
    const int blocks = (argc > 3) ? atoi(argv[3]) : 50;
    /* start index exists so a failed run can resume without re-applying LoRA to blocks already folded
     * (folding is not idempotent: it adds the delta onto whatever is already on disk) */
    const int first = (argc > 4) ? atoi(argv[4]) : 0;

    wubumm_st_t *st = wubumm_st_open(argv[1]);
    if (!st) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }

    int n_full = 0, n_lora = 0;
    for (int b = first; b < blocks; b++) {
        char nm[340], p[620];

        for (int li = 0; li < 3; li++) {
            layer_t L;
            const char *lay = (li == 0) ? "attn.out_proj" : (li == 1) ? "mlp.fc1" : "mlp.fc2";
            if (li == 0)      { L.rows = HIDDEN;  L.cols = INNER;  L.suffix = "out"; L.split = 0; }
            else if (li == 1) { L.rows = 2 * FD;  L.cols = HIDDEN; L.suffix = "ff1"; L.split = 1; }
            else              { L.rows = HIDDEN;  L.cols = FD;     L.suffix = "ff2"; L.split = 0; }

            snprintf(nm, sizeof nm, "blocks.%d.%s.weight", b, lay);
            if (wubumm_st_find(st, nm)) {
                if (copy_i8(st, argv[2], b, nm, &L) != 0) return 1;
                n_full++;
            } else {
                snprintf(nm, sizeof nm, "blocks.%d.%s.lora_A.weight", b, lay);
                if (!wubumm_st_find(st, nm)) { fprintf(stderr, "block %d: no %s\n", b, lay); return 1; }
                char lname[300];
                snprintf(lname, sizeof lname, "blocks.%d.%s", b, lay);
                if (apply_lora(st, argv[2], b, lname, &L) != 0) return 1;
                n_lora++;
            }
        }

        /* adaln_proj is a full replacement in every block; F16 in the adapter, f32 on disk */
        float *w  = malloc((size_t)96768 * 8 * sizeof(float));
        float *bl = malloc((size_t)96768 * sizeof(float));
        if (!w || !bl) return 1;
        snprintf(nm, sizeof nm, "blocks.%d.adaln_proj.linear.weight", b);
        if (wubumm_st_get_f16_as_f32(st, nm, w, (size_t)96768 * 8) != 0) { fprintf(stderr, "FAIL %s\n", nm); return 1; }
        path_for(p, sizeof p, argv[2], b, "adaln_w", "f32");
        if (write_file(p, w, (size_t)96768 * 8 * sizeof(float))) return 1;

        /* most blocks ship the adaln weight only; the bias exists on a few. Keep the base bias when
         * the adapter does not replace it. */
        snprintf(nm, sizeof nm, "blocks.%d.adaln_proj.linear.bias", b);
        if (wubumm_st_find(st, nm)) {
            if (wubumm_st_get_f16_as_f32(st, nm, bl, 96768) != 0) { fprintf(stderr, "FAIL %s\n", nm); return 1; }
            path_for(p, sizeof p, argv[2], b, "adaln_b", "f32");
            if (write_file(p, bl, (size_t)96768 * sizeof(float))) return 1;
        }
        free(w); free(bl);

        if ((b % 5) == 4) {
            printf("  block %d/%d  (full %d, lora %d)\n", b + 1, blocks, n_full, n_lora);
            fflush(stdout);
        }
    }

    wubumm_st_close(st);
    printf("merged %d blocks: %d full-weight linears, %d LoRA linears, %d adaln\n",
           blocks, n_full, n_lora, blocks);
    return 0;
}
