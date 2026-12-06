/* lat_4d_to_seq — convert the DiT engine's 4-D latent dump to the VAE decoder's token layout.
 *
 * in : [int32 c][int32 t][int32 h][int32 w] then float[c][t][h][w]
 * out: [int32 seq][int32 c] with seq = t*h*w, then float[seq][c] in (t,h,w) order
 *
 * The VAE decoder (wubumm_h3_vae.exe) consumes the token layout; the engine stores channels-first.
 * Doing this in C keeps the whole chain C11, and refusing on a size mismatch keeps a wrong layout
 * from silently decoding into a well-formed but meaningless image.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <engine_latent.f32> <vae_latent.f32>\n", argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    int dims[4];
    if (fread(dims, sizeof(int), 4, f) != 4) { fprintf(stderr, "short header\n"); return 1; }
    int C = dims[0], T = dims[1], Hh = dims[2], Ww = dims[3];
    if (C <= 0 || T <= 0 || Hh <= 0 || Ww <= 0 || C > 512 || T > 512 || Hh > 512 || Ww > 512) {
        fprintf(stderr, "implausible dims %d %d %d %d\n", C, T, Hh, Ww);
        return 1;
    }
    long n = (long)C * T * Hh * Ww;
    float *v = (float *)malloc((size_t)n * sizeof(float));
    if (!v) { fprintf(stderr, "OOM %ld floats\n", n); return 1; }
    if ((long)fread(v, sizeof(float), (size_t)n, f) != n) {
        fprintf(stderr, "payload is %ld floats short of %ld\n", n, n);
        return 1;
    }
    fclose(f);

    int seq = T * Hh * Ww;
    FILE *o = fopen(argv[2], "wb");
    if (!o) { perror(argv[2]); return 1; }
    int hdr[2] = { seq, C };
    fwrite(hdr, sizeof(int), 2, o);
    float *row = (float *)malloc((size_t)C * sizeof(float));
    if (!row) { fprintf(stderr, "OOM row\n"); return 1; }
    for (int t = 0; t < T; t++)
        for (int y = 0; y < Hh; y++)
            for (int x = 0; x < Ww; x++) {
                for (int c = 0; c < C; c++) row[c] = v[((long)c * T * Hh + (long)t * Hh + y) * Ww + x];
                fwrite(row, sizeof(float), (size_t)C, o);
            }
    fclose(o);
    free(row); free(v);
    printf("wrote %s: seq %d, channels %d (from %dx%dx%dx%d)\n", argv[2], seq, C, C, T, Hh, Ww);
    return 0;
}
