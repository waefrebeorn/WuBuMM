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
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include "wubu_tok_json.h"
#include "wubu_bpe.h"
#include "wubu_bpe_detok.h"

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

/* Windows CRT translates CRLF on text-mode stdio, which silently deletes every carriage return in a prompt before it
 * reaches the tokenizer. The reference encodes U+000D as token 201, so a CRLF prompt must not lose it: binary mode,
 * always, on both directions. */
static void wubu_binary_stdio(void) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
}

/* One length line: digits then '\n'. Returns 1 on success, 0 at clean EOF, -1 if malformed. */
/* No real prompt is anywhere near this. A frame claiming more is not a prompt, it is a hostile length line: believing
 * it is what turns "want + 2 > cap" into a wrap that keeps the 64 KB buffer while fread() is told to write `want`
 * bytes into it. */
#define WUBU_MAX_FRAME (1u << 28) /* 256 MiB */

static int read_frame_len(unsigned long *out) {
    int ch = getchar();
    if (ch == EOF) return 0;
    unsigned long v = 0;
    int any = 0;
    while (ch != EOF && ch != '\n') {
        if (ch < '0' || ch > '9') return -1;
        v = v * 10 + (unsigned long)(ch - '0');
        any = 1;
        ch = getchar();
    }
    if (!any || ch == EOF) return -1;
    *out = v;
    return 1;
}

static void emit(const int32_t *ids, long k) {
    for (long i = 0; i < k; i++) printf("%d%s", ids[i], i + 1 == k ? "" : " ");
    printf("\n");
    fflush(stdout);
}

/* tools/efence_win32.c exports this; weak so a normal build links without the checker. Blocks already live when main
 * starts are the statically linked CRT's own allocations, not ours. */
extern void efence_ignore_startup(void) __attribute__((weak));

int main(int argc, char **argv) {
    if (efence_ignore_startup) efence_ignore_startup();
    wubu_binary_stdio();
    if (argc < 3) {
        fprintf(stderr, "usage: %s <tokenizer.json> <prompt-file|->|--serve [--count] [--strip-nl] [--repeat N]\n", argv[0]);
        return 2;
    }
    int count_only = 0, strip_nl = 0, decode = 0, skip_special = 0, repeat = 1, serve = !strcmp(argv[2], "--serve");
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--count")) count_only = 1;
        else if (!strcmp(argv[i], "--decode")) decode = 1;
        else if (!strcmp(argv[i], "--skip-special")) skip_special = 1;
        else if (!strcmp(argv[i], "--strip-nl")) strip_nl = 1;
        else if (!strcmp(argv[i], "--repeat")) {
            if (i + 1 >= argc) { fprintf(stderr, "--repeat needs a count\n"); return 2; }
            char *endp = NULL;
            long v = strtol(argv[++i], &endp, 10);
            /* A rejected benchmark is useful; a silently inactive one is not. `--repeat 0` used to skip the loop entirely
             * and print "0 ids" with exit status 0, which reads downstream as an empty prompt. */
            if (!endp || *endp || v < 1 || v > 1000000L || !argv[i][0]) {
                fprintf(stderr, "--repeat needs an integer in 1..1000000, got %s\n", argv[i]);
                return 2;
            }
            repeat = (int)v;
        }
        else {
            /* Typos must be fatal: an ignored `--stip-nl` used to encode the trailing newline while the caller believed it
             * had been stripped. */
            fprintf(stderr, "unknown option %s\n", argv[i]);
            return 2;
        }
    }

    size_t jn = 0;
    char *js = slurp(argv[1], &jn);
    if (!js) { fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
    static wubu_tok_tables t;
    if (wubu_tok_load(&t, js, jn) != 0) { fprintf(stderr, "parse failed\n"); return 2; }
    free(js);

    /* Decode: ids in, text out. The file (or stdin) holds whitespace-separated ids. This direction exists because the
     * engine streams tokens to a user; a tokenizer that can only encode cannot answer what it just produced. */
    if (decode) {
        size_t tn = 0;
        char *ts = slurp(argv[2], &tn);
        if (!ts) { fprintf(stderr, "cannot read %s\n", argv[2]); return 2; }
        int32_t *ids = (int32_t *)malloc((tn + 1u) * sizeof *ids);
        if (!ids) { free(ts); return 2; }
        size_t n_ids = 0;
        for (const char *q = ts; q < ts + tn;) {
            while (q < ts + tn && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
            if (q >= ts + tn) break;
            char *endp = NULL;
            long v = strtol(q, &endp, 10);
            if (endp == q) { fprintf(stderr, "decode: not an id at byte %ld\n", (long)(q - ts)); free(ts); free(ids); return 2; }
            if (v < 0 || v > INT32_MAX) { fprintf(stderr, "decode: id out of range: %ld\n", v); free(ts); free(ids); return 2; }
            ids[n_ids++] = (int32_t)v;
            q = endp;
        }
        free(ts);
        wubu_detok_entry *tab = NULL;
        uint32_t n_tab = 0;
        if (wubu_detok_index(&t, &tab, &n_tab) != 0) { free(ids); return 2; }
        size_t need = wubu_detok_bytes_needed(tab, n_tab, ids, n_ids);
        char *text = (char *)malloc(need);
        if (!text) { free(tab); free(ids); return 2; }
        size_t got = wubu_bpe_detok(tab, n_tab, ids, n_ids, skip_special, text);
        free(tab);
        free(ids);
        if (got == (size_t)-1) { fprintf(stderr, "decode: an id has no entry in the vocabulary\n"); free(text); return 1; }
        fwrite(text, 1, got, stdout);
        free(text);
        return 0;
    }

    /* Serve: length-prefixed frames. A length line, then exactly that many raw bytes, then one reply line of ids.
     * Line framing cannot carry a prompt containing a newline, and every prompt read from a CRLF file does — the first
     * version used newline framing and quietly paid the 80 ms load once per encode because of it. */
    if (serve) {
        size_t cap = 1 << 16;
        char *buf = (char *)malloc(cap);
        if (!buf) return 2;
        for (;;) {
            unsigned long want = 0;
            int st = read_frame_len(&want);
            if (st == 0) break;
            if (st < 0) {
                fprintf(stderr, "malformed frame length\n");
                free(buf); wubu_tok_tables_free(&t); return 1;
            }
            if (want > (unsigned long)WUBU_MAX_FRAME) {
                fprintf(stderr, "frame too large: %lu bytes (max %u) -- refusing, the length line is not trustworthy\n", want, WUBU_MAX_FRAME);
                printf("ERR frame-too-large\n");
                fflush(stdout);
                free(buf); wubu_tok_tables_free(&t); return 1;
            }
            {
                size_t need = (size_t)want + 2u; /* bounded above, so this cannot wrap */
                if (need > cap) {
                    char *nb = (char *)realloc(buf, need);
                    if (!nb) { free(buf); wubu_tok_tables_free(&t); return 2; }
                    buf = nb; cap = need;
                }
            }
            size_t got = fread(buf, 1, (size_t)want, stdin);
            if (got != (size_t)want) {
                fprintf(stderr, "short frame: wanted %lu bytes, got %zu\n", want, got);
                free(buf); wubu_tok_tables_free(&t); return 1;
            }
            size_t idcap = wubu_bpe_max_ids((size_t)want);
            int32_t *ids = (int32_t *)malloc(idcap * sizeof *ids);
            if (!ids) { free(buf); wubu_tok_tables_free(&t); return 2; }
            long k = wubu_bpe_encode(&t, buf, (size_t)want, ids, idcap);
            if (k == WUBU_BPE_ERR_CAP) {
                fprintf(stderr, "frame: ids buffer too small (%zu)\n", idcap);
                printf("ERR ids-buffer-too-small\n"); fflush(stdout);
            } else if (k < 0) {
                fprintf(stderr, "frame: no id for a symbol (%ld)\n", k);
                printf("ERR no-id-for-symbol\n"); fflush(stdout);
            } else if (count_only) { printf("%ld\n", k); fflush(stdout); }
            /* An empty prompt is legitimate and yields zero ids. That must look like neither a failure (blank line) nor
             * a single id, so it gets its own token and the client maps it back to []. */
            else if (k == 0) { printf("EMPTY\n"); fflush(stdout); }
            else emit(ids, k);
            free(ids);
        }
        free(buf);
        wubu_tok_tables_free(&t);
        return 0;
    }

    size_t n = 0;
    char *text = slurp(argv[2], &n);
    if (!text) { fprintf(stderr, "cannot read %s\n", argv[2]); return 2; }
    if (strip_nl && n) {
        /* One line terminator, not one byte. A CRLF file's terminator is two bytes, and stripping only the LF left a CR
         * that the model then tokenised as content -- the flag appeared to work while silently encoding a stray '\r'.
         * A lone CR (classic-Mac) is not a terminator and is left alone. Exactly one terminator goes, so "a\n\n" keeps
         * its blank line: stripping everything would quietly eat intentional trailing whitespace. */
        if (n >= 2 && text[n - 2] == '\r' && text[n - 1] == '\n') n -= 2;
        else if (text[n - 1] == '\n') n -= 1;
    }

    size_t idcap = wubu_bpe_max_ids(n);
    int32_t *ids = (int32_t *)malloc(idcap * sizeof *ids);
    if (!ids) { free(text); return 2; }

    clock_t t0 = clock();
    long n_ids = 0;
    for (int r = 0; r < repeat; r++) {
        n_ids = wubu_bpe_encode(&t, text, n, ids, idcap);
        if (n_ids < 0) {
            if (n_ids == WUBU_BPE_ERR_CAP) fprintf(stderr, "encode failed: ids buffer too small (%zu ids for %zu bytes)\n", idcap, n);
            else fprintf(stderr, "encode failed: no id for a symbol (%ld)\n", n_ids);
            free(ids); free(text); return 1;
        }
    }
    double ms = (double)(clock() - t0) * 1000.0 / CLOCKS_PER_SEC / (repeat > 0 ? repeat : 1);

    if (count_only) printf("%ld\n", n_ids);
    else emit(ids, n_ids);
    if (repeat > 1 || !count_only)
        fprintf(stderr, "%zu bytes, %ld ids, %.3f ms/encode over %d runs\n", n, n_ids, ms, repeat);

    free(ids);
    free(text);
    wubu_tok_tables_free(&t);
    return 0;
}
