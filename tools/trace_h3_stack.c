/* trace_h3_stack.c -- hidden state after every block, for localising where an error accumulates.
 *
 * Same include-the-TU trick as test_h3_block.c, so it traces the shipped forward_block. Writes a raw
 * float32 stream: block 0 state, block 1 state, ... (tok * HIDDEN floats each, no header). Compare
 * against gen_h3_block_golden.py's stack trace in python.
 *
 *   H3_WEIGHTS_DIR=D:/models/h3_q8_convrot ./build/trace_h3_stack.exe build/_stack_trace_convrot.f32
 */
#define main engine_main_unused
#include "../src/wubumm_h3_engine.c"
#undef main

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    const char *out = (argc > 1) ? argv[1] : "build/_stack_trace_c.f32";
    const int tok = 8;
    char px[256], pt[256];
    snprintf(px, sizeof px, "build/_blk0_x.f32");
    snprintf(pt, sizeof pt, "build/_blk0_temb.f32");

    FILE *f = fopen(px, "rb");
    if (!f) { perror(px); return 2; }
    int hdr[2];
    if (fread(hdr, 4, 2, f) != 2) return 2;
    float *x = malloc((size_t)tok * H3_HIDDEN * sizeof(float));
    if (!x || fread(x, sizeof(float), (size_t)tok * H3_HIDDEN, f) != (size_t)tok * H3_HIDDEN) return 2;
    fclose(f);

    float temb[H3_TE_DIM];
    f = fopen(pt, "rb");
    if (!f) { perror(pt); return 2; }
    if (fread(temb, sizeof(float), H3_TE_DIM, f) != H3_TE_DIM) return 2;
    fclose(f);

    if (h3_init(NULL) != 0) return 1;

    int adaln_idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float *rc = malloc((size_t)tok * H3_ROPE_DIM * sizeof(float));
    float *rs = malloc((size_t)tok * H3_ROPE_DIM * sizeof(float));
    for (size_t i = 0; i < (size_t)tok * H3_ROPE_DIM; i++) { rc[i] = 1.0f; rs[i] = 0.0f; }

    FILE *o = fopen(out, "wb");
    if (!o) { perror(out); return 2; }
    for (int b = 0; b < H3_LAYERS; b++) {
        forward_block(&blocks[b], x, tok, temb, adaln_idx, rc, rs);
        fwrite(x, sizeof(float), (size_t)tok * H3_HIDDEN, o);
    }
    fclose(o);
    printf("wrote %s (%d blocks, convrot=%d)\n", out, H3_LAYERS, convrot_on);
    return 0;
}
