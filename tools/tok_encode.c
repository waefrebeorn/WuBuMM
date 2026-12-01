/* tok_encode.c — the engine's tokenizer entry point: tokenizer.json in, ids out.
 *
 *   wubumm_tok_encode <tokenizer.json> <prompt-file|-> [--count] [--strip-nl] [--repeat N]
 *
 * Reads the prompt as raw bytes (so nothing is silently trimmed), encodes it with wubu_bpe_encode, and prints the ids
 * space-separated. --count prints just the number of ids; --strip-nl drops one trailing newline, which is what you want
 * for a prompt stored in a file but what the reference does NOT do implicitly — the default keeps the bytes as given.
 * --repeat runs the encode N times and reports milliseconds per encode on stderr, so the same binary measures cost.
 *
 * build: gcc -O2 -std=c11 -I src tools/tok_encode.c -o build/wubumm_tok_encode.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "wubu_tok_json.h"
#include "wubu_bpe.h"

static char *slurp(const char *path, size_t *n) {
    FILE *f = strcmp(path, "-") ? fopen(path, "rb") : stdin;
    if (!f) return NULL;
    size_t cap = 1 << 16, len = 0;
    char *b = (char *)malloc(cap);
    if (!b) return NULL;
    for (;;) {
        if (len == cap) {
            char *nb = (char *)realloc(b, cap * 2);
            if (!nb) { free(b); return NULL; }
            b = nb; cap *= 2;
        }
        size_t g = fread(b + len, 1, cap - len, f);
        len += g;
        if (g == 0) break;
    }
    if (f != stdin) fclose(f);
    *n = len;
    return b;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <tokenizer.json> <prompt-file|-> [--count] [--strip-nl] [--repeat N]\n", argv[0]);
        return 2;
    }
    int count_only = 0, strip_nl = 0, repeat = 1;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--count")) count_only = 1;
        else if (!strcmp(argv[i], "--strip-nl")) strip_nl = 1;
        else if (!strcmp(argv[i], "--repeat") && i + 1 < argc) repeat = atoi(argv[++i]);
    }

    size_t jn = 0;
    char *js = slurp(argv[1], &jn);
    if (!js) { fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
    static wubu_tok_tables t;
    if (wubu_tok_load(&t, js, jn) != 0) { fprintf(stderr, "parse failed\n"); return 2; }
    free(js);

    size_t n = 0;
    char *text = slurp(argv[2], &n);
    if (!text) { fprintf(stderr, "cannot read %s\n", argv[2]); return 2; }
    if (strip_nl && n && text[n - 1] == '\n') n--;

    /* worst case is one id per byte, plus added tokens never shrink that bound */
    int32_t *ids = (int32_t *)malloc((n + 1) * sizeof *ids);
    if (!ids) { free(text); return 2; }

    clock_t t0 = clock();
    long n_ids = 0;
    for (int r = 0; r < repeat; r++) {
        n_ids = wubu_bpe_encode(&t, text, n, ids, n + 1);
        if (n_ids < 0) { fprintf(stderr, "encode failed (%ld)\n", n_ids); free(ids); free(text); return 1; }
    }
    double ms = (double)(clock() - t0) * 1000.0 / CLOCKS_PER_SEC / (repeat > 0 ? repeat : 1);

    if (count_only) printf("%ld\n", n_ids);
    else for (long i = 0; i < n_ids; i++) printf("%d%s", ids[i], i + 1 == n_ids ? "\n" : " ");
    if (repeat > 1 || !count_only)
        fprintf(stderr, "%zu bytes, %ld ids, %.3f ms/encode over %d runs\n", n, n_ids, ms, repeat);

    free(ids);
    free(text);
    wubu_tok_tables_free(&t);
    return 0;
}
