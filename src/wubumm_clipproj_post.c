/* wubumm_clipproj_post.c — Apply ClipProj to 4B embeddings
 * Takes [L, 2560] from 4B encoder, applies ClipProj → [L, 5120]
 * Formula: out = ((h - mean_in) / std_in) @ W * std_out + mean_out + sink_out
 * W is [2560, 5120] stored row-major as .f32
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#define CLIPPROJ_IN  2560
#define CLIPPROJ_OUT 5120

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "Usage: %s <in_embeds.f32> <W.f32> <mean_in.f32> <std_in.f32> <mean_out.f32> <std_out.f32> [sink_out.f32] <out_embeds.f32>\n", argv[0]);
        return 1;
    }

    /* Load input embeddings [seq, 2560] */
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("input"); return 1; }
    int hdr[2];
    fread(hdr, sizeof(int), 2, f);
    int seq = hdr[0];
    printf("[ClipProj] Input: %d tokens x %d\n", seq, hdr[1]);
    float *inp = (float*)malloc(seq * CLIPPROJ_IN * sizeof(float));
    fread(inp, sizeof(float), seq * CLIPPROJ_IN, f);
    fclose(f);

    /* Load W [2560, 5120] */
    f = fopen(argv[2], "rb");
    if (!f) { perror("W"); return 1; }
    fseek(f, 0, SEEK_END);
    long wsize = ftell(f) / sizeof(float);
    fseek(f, 0, SEEK_SET);
    float *W = (float*)malloc(wsize * sizeof(float));
    fread(W, sizeof(float), wsize, f);
    fclose(f);
    printf("[ClipProj] W: %ld floats (%d x %d)\n", wsize, CLIPPROJ_IN, CLIPPROJ_OUT);

    /* Load stats */
    float *mean_in = (float*)malloc(CLIPPROJ_IN * sizeof(float));
    float *std_in = (float*)malloc(CLIPPROJ_IN * sizeof(float));
    float *mean_out = (float*)malloc(CLIPPROJ_OUT * sizeof(float));
    float *std_out = (float*)malloc(CLIPPROJ_OUT * sizeof(float));
    float *sink_out = (float*)malloc(CLIPPROJ_OUT * sizeof(float));

    f = fopen(argv[3], "rb"); fread(mean_in, sizeof(float), CLIPPROJ_IN, f); fclose(f);
    f = fopen(argv[4], "rb"); fread(std_in, sizeof(float), CLIPPROJ_IN, f); fclose(f);
    f = fopen(argv[5], "rb"); fread(mean_out, sizeof(float), CLIPPROJ_OUT, f); fclose(f);
    f = fopen(argv[6], "rb"); fread(std_out, sizeof(float), CLIPPROJ_OUT, f); fclose(f);

    int has_sink = (argc >= 9);
    if (has_sink) {
        f = fopen(argv[7], "rb"); fread(sink_out, sizeof(float), CLIPPROJ_OUT, f); fclose(f);
    } else {
        memset(sink_out, 0, CLIPPROJ_OUT * sizeof(float));
    }

    /* Apply ClipProj: out[seq, 5120] */
    float *out = (float*)malloc(seq * CLIPPROJ_OUT * sizeof(float));
    printf("[ClipProj] Projecting %d tokens...\n", seq);

    for (int i = 0; i < seq; i++) {
        float *hin = inp + i * CLIPPROJ_IN;
        float *hout = out + i * CLIPPROJ_OUT;

        /* Normalize: h_norm[j] = (hin[j] - mean_in[j]) / std_in[j] */
        float h_norm[CLIPPROJ_IN];
        for (int j = 0; j < CLIPPROJ_IN; j++) {
            h_norm[j] = (hin[j] - mean_in[j]) / std_in[j];
        }

        /* Matrix multiply: out = h_norm @ W */
        /* W is [CLIPPROJ_IN, CLIPPROJ_OUT] row-major: W[j, k] = W[j*CLIPPROJ_OUT + k] */
        for (int k = 0; k < CLIPPROJ_OUT; k++) {
            float sum = 0;
            for (int j = 0; j < CLIPPROJ_IN; j++) {
                sum += h_norm[j] * W[j * CLIPPROJ_OUT + k];
            }
            /* Scale and shift */
            hout[k] = sum * std_out[k] + mean_out[k] + sink_out[k];
        }
    }

    /* Save output */
    const char *outpath = has_sink ? argv[8] : argv[7];
    f = fopen(outpath, "wb");
    if (!f) { perror("output"); return 1; }
    int ohdr[2] = {seq, CLIPPROJ_OUT};
    fwrite(ohdr, sizeof(int), 2, f);
    fwrite(out, sizeof(float), seq * CLIPPROJ_OUT, f);
    fclose(f);

    printf("[ClipProj] Saved %s (%d x %d)\n", outpath, seq, CLIPPROJ_OUT);

    free(inp); free(out); free(W);
    free(mean_in); free(std_in); free(mean_out); free(std_out); free(sink_out);
    return 0;
}
