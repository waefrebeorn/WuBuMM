/* lat_to_vae.c - C11 converter: engine latent dump -> VAE decoder input.
 *
 * The engine writes <4 int32 header><float32 latent> in channel-major order
 * [c][t][h][w]. The VAE decoder (src/wubumm_h3_vae.c) wants
 * <int32 seq><int32 24><float32 [seq][24]> with seq = t*h*w, token-major.
 *
 * Usage: lat_to_vae.exe <engine_latent.f32> <out_latents.bin>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <engine_latent.f32> <out_latents.bin>\n", argv[0]);
        return 1;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
    int hdr[4];
    if (fread(hdr, sizeof(int), 4, f) != 4) { fprintf(stderr, "short header\n"); return 1; }
    long pos = ftell(f);
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f) - pos;
    fseek(f, pos, SEEK_SET);
    long nfloats = bytes / (long)sizeof(float);

    int C, T, H, W;
    if ((long)hdr[0] * hdr[1] * hdr[2] * hdr[3] == nfloats) {
        C = hdr[0]; T = hdr[1]; H = hdr[2]; W = hdr[3];
    } else if (nfloats % (24 * 4) == 0) {
        /* header was not dims: assume 24 channels, T from the remaining factors */
        C = 24;
        long rest = nfloats / C;         /* = T*H*W */
        T = 4;
        H = (int)(rest / (T * 4));
        W = (int)(rest / ((long)T * H));
        fprintf(stderr, "[lat_to_vae] header not dims (hdr=%d,%d,%d,%d); guessed C=%d T=%d H=%d W=%d\n",
                hdr[0], hdr[1], hdr[2], hdr[3], C, T, H, W);
    } else {
        fprintf(stderr, "cannot interpret: %ld floats, header %d %d %d %d\n",
                nfloats, hdr[0], hdr[1], hdr[2], hdr[3]);
        return 1;
    }
    if ((long)C * T * H * W != nfloats) {
        fprintf(stderr, "dim mismatch: %dx%dx%dx%d = %ld != %ld\n", C, T, H, W,
                (long)C * T * H * W, nfloats);
        return 1;
    }

    float *src = malloc((size_t)nfloats * sizeof(float));
    if (!src) return 1;
    if (fread(src, sizeof(float), (size_t)nfloats, f) != (size_t)nfloats) {
        fprintf(stderr, "short read\n"); return 1;
    }
    fclose(f);

    const int seq = T * H * W;
    FILE *o = fopen(argv[2], "wb");
    if (!o) { fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
    int d[2] = { seq, C };
    fwrite(d, sizeof(int), 2, o);

    /* channel-major [c][t][h][w] -> token-major [t][h][w][c] */
    float *row = malloc((size_t)C * sizeof(float));
    for (int t = 0; t < T; t++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                for (int c = 0; c < C; c++)
                    row[c] = src[(((size_t)c * T + t) * H + y) * W + x];
                fwrite(row, sizeof(float), (size_t)C, o);
            }
    free(row);
    free(src);
    fclose(o);
    printf("[lat_to_vae] %d x %d x %d x %d -> %d tokens x %d ch\n", C, T, H, W, seq, C);
    return 0;
}
