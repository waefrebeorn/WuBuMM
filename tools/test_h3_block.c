/* test_h3_block.c -- run ONE H3 DiT block through the engine's own forward_block and diff it against
 * the torch golden (tools/gen_h3_block_golden.py).
 *
 * The engine's forward_block is static inside wubumm_h3_engine.c, so this harness includes that
 * translation unit with main renamed. That is deliberate: it tests the exact code the engine runs,
 * not a copy of it that can drift.
 *
 * Positions are zero here (rotary factor = identity); RoPE has its own gates.
 *
 *   cc -std=c11 -O2 -mavx2 -mfma -fopenmp -static -o build/test_h3_block.exe tools/test_h3_block.c \
 *      src/wubumm_h3block_q8.c src/wubumm_graph.c src/wubumm_revolver.c src/gemv_int8_fast.c \
 *      src/wubumm_h3_rope.c src/wubumm_h3_rope_tables.c src/wubumm_h3_convrot.c src/wubumm_h3_time.c -lm
 */
#define main engine_main_unused
#define H3_TEST_BLOCK_HOOK
#include "../src/wubumm_h3_engine.c"
#undef main

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

static float *read_f32(const char *path, size_t n, int skip_hdr)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    if (skip_hdr) { int h[2]; if (fread(h, 4, 2, f) != 2) exit(2); }
    float *buf = malloc(n * sizeof(float));
    if (!buf || fread(buf, sizeof(float), n, f) != n) { fprintf(stderr, "short read %s\n", path); exit(2); }
    fclose(f);
    return buf;
}

int main(int argc, char **argv)
{
    const int stack = (argc > 1 && strcmp(argv[1], "stack") == 0);
    const int bl = (argc > 1 && !stack) ? atoi(argv[1]) : 0;
    char px[256], pt[256], pw[256];
    snprintf(px, sizeof px, "build/_blk%d_x.f32", bl);
    snprintf(pt, sizeof pt, "build/_blk%d_temb.f32", bl);
    snprintf(pw, sizeof pw, "build/%s.f32", stack ? "_stack_want" : "_blk0_want_tag");
    if (!stack) snprintf(pw, sizeof pw, "build/_blk%d_want.f32", bl);

    const int tok = 8;
    float *x = read_f32(px, (size_t)tok * H3_HIDDEN, 1);
    float *temb = read_f32(pt, H3_TE_DIM, 0);
    float *want = read_f32(pw, (size_t)tok * H3_HIDDEN, 0);

    if (h3_init(NULL) != 0) { fprintf(stderr, "h3_init failed (weights dir)\n"); return 1; }

    /* tags: all video (0) -> AdaLN slot 0, which is what the golden used. */
    int adaln_idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int tags[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float *rc = malloc((size_t)tok * H3_ROPE_DIM * sizeof(float));
    float *rs = malloc((size_t)tok * H3_ROPE_DIM * sizeof(float));
    /* positions are zero -> every angle is zero -> cos 1, sin 0. RoPE itself is covered by the rope
     * fixture / unit / packed-layout gates, so this harness tests modulation, qk-norm, attention,
     * the gated residual and the MLP without rope in the way. */
    for (size_t i = 0; i < (size_t)tok * H3_ROPE_DIM; i++) { rc[i] = 1.0f; rs[i] = 0.0f; }

    if (stack) {
        for (int b = 0; b < H3_LAYERS; b++) forward_block(&blocks[b], x, tok, temb, adaln_idx, rc, rs);
    } else {
        forward_block(&blocks[bl], x, tok, temb, adaln_idx, rc, rs);
    }

    if (getenv("H3_BLOCK_DEBUG")) {
        /* the same projection forward_block does, printed, so a divergence can be bisected */
        static float adaln[6 * 3 * H3_HIDDEN];
        for (int i = 0; i < 6 * 3 * H3_HIDDEN; i++) {
            double acc = blocks[bl].ada_b[i];
            const float *wrow = blocks[bl].ada_w + (size_t)i * H3_TE_DIM;
            for (int j = 0; j < H3_TE_DIM; j++) acc += wrow[j] * temb[j];
            adaln[i] = (float)acc;
        }
        printf("DBG temb[0..3] %.6f %.6f %.6f %.6f\n", temb[0], temb[1], temb[2], temb[3]);
        printf("DBG shift_a %.6f %.6f %.6f\n", adaln[0], adaln[1], adaln[2]);
        printf("DBG scale_a %.6f %.6f %.6f\n", adaln[H3_HIDDEN], adaln[H3_HIDDEN + 1], adaln[H3_HIDDEN + 2]);
        printf("DBG gate_a  %.6f %.6f %.6f\n", adaln[2 * H3_HIDDEN], adaln[2 * H3_HIDDEN + 1], adaln[2 * H3_HIDDEN + 2]);
        printf("DBG gate_m  %.6f %.6f %.6f\n", adaln[5 * H3_HIDDEN], adaln[5 * H3_HIDDEN + 1], adaln[5 * H3_HIDDEN + 2]);
        printf("DBG convrot_on %d\n", convrot_on);
    }

    double dot = 0, na = 0, nb = 0, mx = 0;
    for (size_t i = 0; i < (size_t)tok * H3_HIDDEN; i++) {
        dot += (double)x[i] * want[i];
        na += (double)x[i] * x[i];
        nb += (double)want[i] * want[i];
        const double d = fabs((double)x[i] - want[i]);
        if (d > mx) mx = d;
    }
    const double cos = dot / (sqrt(na) * sqrt(nb) + 1e-30);
    printf("%s %d: cos %.9f  max|diff| %.6g  rms %.6f vs %.6f\n", stack ? "stack" : "block", bl, cos, mx, sqrt(na / ((double)tok * H3_HIDDEN)),
           sqrt(nb / ((double)tok * H3_HIDDEN)));
    const int pass = cos >= 0.999;
    printf("H3 BLOCK %d: %s\n", bl, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
