/* tools/scale_f32.c — multiply every float in a file by a constant (in place copy).
 * Usage: scale_f32 <in> <out> <factor> [skip_floats]
 * C11 only; exists so conditioning-scale probes never need a scripting language. */
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s <in> <out> <factor> [skip_floats]\n", argv[0]); return 1; }
    double f = atof(argv[3]);
    long skip = argc > 4 ? atol(argv[4]) : 0;
    FILE *in = fopen(argv[1], "rb");
    if (!in) { perror("in"); return 1; }
    FILE *out = fopen(argv[2], "wb");
    if (!out) { perror("out"); return 1; }
    long idx = 0;
    float buf[65536];
    size_t n;
    while ((n = fread(buf, sizeof(float), 65536, in)) > 0) {
        for (size_t i = 0; i < n; i++, idx++)
            if (idx >= skip) buf[i] = (float)(buf[i] * f);
        fwrite(buf, sizeof(float), n, out);
    }
    fclose(in); fclose(out);
    fprintf(stderr, "scaled %ld floats by %g (skip %ld)\n", idx, f, skip);
    return 0;
}
