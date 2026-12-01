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

/* Whitespace-separated ids. On failure *err names the reason so a server can answer ERR without dying: a bad frame must not
 * take the process down while a generation is in flight. */
static int parse_ids(const char *ts, size_t tn, int32_t **out, size_t *n_out, const char **err) {
    int32_t *ids = (int32_t *)malloc((tn + 1u) * sizeof *ids);
    if (!ids) { *err = "out-of-memory"; return -1; }
    size_t n = 0;
    for (const char *q = ts; q < ts + tn;) {
        while (q < ts + tn && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
        if (q >= ts + tn) break;
        /* Digits accumulated by hand, never strtol: a frame buffer is exactly as long as the length line said, with no NUL
         * after it, so strtol on the last id walks into the previous frame's leftovers and returns a different number. That
         * is not theoretical -- it decoded a valid id as a missing one and looked like a broken vocabulary. */
        if (*q < '0' || *q > '9') { free(ids); *err = "not-an-id"; return -1; }
        long long v = 0;
        while (q < ts + tn && *q >= '0' && *q <= '9') {
            v = v * 10 + (long long)(*q - '0');
            if (v > INT32_MAX) { free(ids); *err = "id-out-of-range"; return -1; }
            q++;
        }
        ids[n++] = (int32_t)v;
    }
    *out = ids;
    *n_out = n;
    *err = NULL;
    return 0;
}

/* Emits one reply: a length line, then exactly that many raw bytes. Decoded text can contain newlines and NULs, so the
 * reply cannot be line-framed the way ids are; a length line stays parseable even for text that is itself "123\n". */
static void emit_bytes(const char *p, size_t n) {
    printf("%zu\n", n);
    if (n) fwrite(p, 1, n, stdout);
    fflush(stdout);
}

/* One buffer, one fwrite. A printf per id measured 2.9 us out of a 3.5 us reply (130 ids) -- all of it stream locking and
 * format parsing, while the payload is three digits. Replies are the hot path for a streaming engine, so the digits are
 * formatted by hand into a single buffer and written once. Same bytes out, verified by the CLI stress stage. */
static void emit(const int32_t *ids, long k) {
    if (k <= 0) { fputs("\n", stdout); fflush(stdout); return; }
    size_t cap = (size_t)k * 12u + 2u;
    char *buf = (char *)malloc(cap);
    if (!buf) {
        for (long i = 0; i < k; i++) printf("%d%s", ids[i], i + 1 == k ? "" : " ");
        printf("\n");
        fflush(stdout);
        return;
    }
    size_t n = 0;
    for (long i = 0; i < k; i++) {
        char tmp[12];
        int d = 0;
        unsigned v = ids[i] < 0 ? 0u : (unsigned)ids[i];
        do { tmp[d++] = (char)('0' + (int)(v % 10u)); v /= 10u; } while (v);
        if (i) buf[n++] = ' ';
        while (d) buf[n++] = tmp[--d];
    }
    buf[n++] = '\n';
    fwrite(buf, 1, n, stdout);
    fflush(stdout);
    free(buf);
}

/* tools/efence_win32.c exports this; weak so a normal build links without the checker. Blocks already live when main
 * starts are the statically linked CRT's own allocations, not ours. */
extern void efence_ignore_startup(void) __attribute__((weak));

/* One encode frame's reply, exactly as --serve has always written it: ids, EMPTY, or ERR. Shared with --serve-both. */
static void encode_reply(const wubu_tok_tables *t, const char *buf, size_t want, int count_only) {
    size_t idcap = wubu_bpe_max_ids(want);
    int32_t *ids = (int32_t *)malloc(idcap * sizeof *ids);
    if (!ids) { printf("ERR out-of-memory\n"); fflush(stdout); return; }
    long k = wubu_bpe_encode(t, buf, want, ids, idcap);
    if (k == WUBU_BPE_ERR_PATTERN) {
        /* Refuse loudly: this vocabulary does not follow the rules implemented here. */
        fprintf(stderr, "frame: encode refused -- %s\n", wubu_bpe_unsupported_reason(t));
        printf("ERR unsupported-pretokenizer\n");
    } else if (k == WUBU_BPE_ERR_CAP) {
        fprintf(stderr, "frame: ids buffer too small (%zu)\n", idcap);
        printf("ERR ids-buffer-too-small\n");
    } else if (k < 0) {
        fprintf(stderr, "frame: no id for a symbol (%ld)\n", k);
        printf("ERR no-id-for-symbol\n");
    } else if (count_only) {
        printf("%ld\n", k);
    } else if (k == 0) {
        /* An empty prompt is legitimate and yields zero ids. That must look like neither a failure (blank line) nor a
         * single id, so it gets its own token and the client maps it back to []. */
        printf("EMPTY\n");
    } else {
        emit(ids, k);
    }
    fflush(stdout);
    free(ids);
}

#if defined(_WIN32)
#include <windows.h>
/* QPC, not clock(): 27 us per decode is far below clock()'s 1 ms tick, so a coarse clock would report the benchmark as
 * noise. */
static double wubu_now_s(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
static double wubu_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

int main(int argc, char **argv) {
    if (efence_ignore_startup) efence_ignore_startup();
    wubu_binary_stdio();
    if (argc < 3) {
        fprintf(stderr,
                "usage: %s <tokenizer.json> <prompt-file|-> [--count] [--strip-nl] [--repeat N]\n"
                "       %s <tokenizer.json> <ids-file|-> --decode [--stream]\n"
                "       %s <tokenizer.json> --serve [--count] [--strip-nl] [--repeat N]\n"
                "       %s <tokenizer.json> --serve-decode [--stream]\n"
                "       %s <tokenizer.json> --serve-both [--stream]   (payload starts with tag byte 'E' or 'D')\n",
                argv[0], argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }
    int count_only = 0, strip_nl = 0, decode = 0, skip_special = 0, stream = 0, repeat = 1, bench = 0, bench_enc = 0,
        serve = !strcmp(argv[2], "--serve"), serve_decode = !strcmp(argv[2], "--serve-decode"),
        serve_both = !strcmp(argv[2], "--serve-both");
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--count")) count_only = 1;
        else if (!strcmp(argv[i], "--decode")) decode = 1;
        else if (!strcmp(argv[i], "--bench")) bench = 1;
        else if (!strcmp(argv[i], "--bench-encode")) bench_enc = 1;
        else if (!strcmp(argv[i], "--skip-special")) skip_special = 1;
        else if (!strcmp(argv[i], "--stream")) stream = 1;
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

    /* Encode with no pipe and no framing: the counterpart measurement, so the 23x gap between encode and decode is
     * attributed to the merge loop rather than to the transport. */
    if (bench_enc) {
        size_t tn = 0;
        char *ts = slurp(argv[2], &tn);
        if (!ts) { fprintf(stderr, "cannot read %s\n", argv[2]); return 2; }
        int reps = repeat > 1 ? repeat : 200;
        size_t idcap = tn + 16u;
        int32_t *ids = (int32_t *)malloc(idcap * sizeof *ids);
        if (!ids) { free(ts); return 2; }
        long k = wubu_bpe_encode(&t, ts, tn, ids, idcap);
        if (k < 0) { fprintf(stderr, "bench-encode: encode failed\n"); free(ids); free(ts); return 1; }
        double t0 = wubu_now_s();
        for (int r = 0; r < reps; r++) (void)wubu_bpe_encode(&t, ts, tn, ids, idcap);
        double dt = wubu_now_s() - t0;
        printf("encode in-process %7.2f us/frame  %6.3f us/byte  %8.0f ids/s  (%ld ids from %zu bytes x %d reps)\n",
               dt * 1e6 / (double)reps, dt * 1e6 / ((double)reps * (double)tn), (double)k * (double)reps / dt, k, tn,
               reps);
        free(ids);
        free(ts);
        return 0;
    }

    /* Cost of the decode path with no pipe in the way. The engine links this header, so this -- not the serve loop's
     * ~19 us/frame -- is what a sampler step actually pays. Reports batch and one-id-at-a-time, and proves they agree:
     * a benchmark whose two paths disagree is measuring something other than what the engine runs. */
    if (bench) {
        size_t tn = 0;
        char *ts = slurp(argv[2], &tn);
        if (!ts) { fprintf(stderr, "cannot read %s\n", argv[2]); return 2; }
        int32_t *ids = NULL;
        size_t n_ids = 0;
        const char *perr = NULL;
        if (parse_ids(ts, tn, &ids, &n_ids, &perr) != 0) { fprintf(stderr, "bench: %s\n", perr); free(ts); return 2; }
        free(ts);
        if (n_ids == 0) { fprintf(stderr, "bench: no ids\n"); free(ids); return 2; }
        wubu_detok_entry *tab = NULL;
        uint32_t n_tab = 0;
        if (wubu_detok_index(&t, &tab, &n_tab) != 0) { free(ids); return 2; }
        int reps = repeat > 1 ? repeat : 200;
        size_t need = wubu_detok_bytes_needed(tab, n_tab, ids, n_ids) + 8u;
        char *text = (char *)malloc(need);
        char *joined = (char *)malloc(need + 64u);
        if (!text || !joined) { free(text); free(joined); free(tab); free(ids); return 2; }
        size_t ref_n = wubu_bpe_detok(tab, n_tab, ids, n_ids, 0, text);
        if (ref_n == (size_t)-1) { fprintf(stderr, "bench: an id has no entry in the vocabulary\n"); free(text); free(joined); free(tab); free(ids); return 1; }

        double t0 = wubu_now_s(), t1;
        for (int r = 0; r < reps; r++) (void)wubu_bpe_detok(tab, n_tab, ids, n_ids, 0, text);
        t1 = wubu_now_s();
        double dt = t1 - t0;
        double calls = (double)reps, nid = (double)n_ids;
        printf("batch        %8.2f us/frame   %7.3f us/id   %8.0f ids/s    (%d ids x %d reps)\n",
               dt * 1e6 / calls, dt * 1e6 / (calls * nid), nid * calls / dt, (int)n_ids, reps);

        wubu_detok_stream st;
        st.pend = NULL;
        st.n = 0;
        st.cap = 0;
        size_t jn = 0;
        char payload[32];
        t0 = wubu_now_s();
        for (int r = 0; r < reps; r++) {
            for (size_t k = 0; k < n_ids; k++) {
                int pl = snprintf(payload, sizeof payload, "%d", ids[k]);
                char *chunk = NULL;
                const char *cerr = NULL;
                long cn = wubu_detok_frame(tab, n_tab, payload, (size_t)pl, 0, &st, &chunk, &cerr);
                if (cn < 0) {
                    fprintf(stderr, "bench: %s\n", cerr ? cerr : "frame error");
                    free(chunk); free(st.pend); free(text); free(joined); free(tab); free(ids);
                    return 1;
                }
                if (r == 0 && cn > 0) { memcpy(joined + jn, chunk, (size_t)cn); jn += (size_t)cn; }
                free(chunk);
            }
        }
        t1 = wubu_now_s();
        double dt2 = t1 - t0;
        double toks = calls * nid;
        printf("one id/step  %8.2f us/token   %7.3f us/id   %8.0f tokens/s  (pending ids re-decoded each step)\n",
               dt2 * 1e6 / toks, dt2 * 1e6 / toks, toks / dt2);
        printf("stream==batch %s\n", (jn == ref_n && memcmp(joined, text, ref_n) == 0) ? "yes" : "NO");
        free(st.pend);
        free(joined);
        free(text);
        free(tab);
        free(ids);
        return 0;
    }

    /* Decode: ids in, text out. The file (or stdin) holds whitespace-separated ids. This direction exists because the
     * engine streams tokens to a user; a tokenizer that can only encode cannot answer what it just produced. */
    if (decode) {
        size_t tn = 0;
        char *ts = slurp(argv[2], &tn);
        if (!ts) { fprintf(stderr, "cannot read %s\n", argv[2]); return 2; }
        int32_t *ids = NULL;
        size_t n_ids = 0;
        const char *perr = NULL;
        if (parse_ids(ts, tn, &ids, &n_ids, &perr) != 0) {
            fprintf(stderr, "decode: %s\n", perr); free(ts); return 2;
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

    /* Decode server, plus the combined server that answers both directions in one process -- the engine generates ids and
     * needs text back without a second connection or a temp file per step.
     *
     * --serve-decode: payload is ASCII ids, reply is <len>\n then raw UTF-8 (decoded text contains newlines and NULs, so a
     * line-framed reply would corrupt on the first newline). --serve-both adds a one-byte tag to the payload: 'E' for
     * encode, 'D' for decode; encode replies are byte-identical to --serve, so one client loop can read both. The
     * single-direction modes keep their old framing exactly, so no existing client breaks.
     *
     * With --stream the decoder carries a trailing incomplete UTF-8 sequence between frames: a character split across two
     * tokens is emitted once, whole. The held-back bytes live in this loop, not in the frame, so an 'E' frame arriving
     * between two halves of a character does not discard it. */
    if (serve_decode || serve_both) {
        wubu_detok_entry *tab = NULL;
        uint32_t n_tab = 0;
        if (wubu_detok_index(&t, &tab, &n_tab) != 0) { wubu_tok_tables_free(&t); return 2; }
        size_t cap = 1 << 16;
        char *buf = (char *)malloc(cap);
        wubu_detok_stream dstream;
        dstream.pend = NULL;
        dstream.n = 0;
        dstream.cap = 0;
        if (!buf) { free(tab); wubu_tok_tables_free(&t); return 2; }
        for (;;) {
            unsigned long want = 0;
            int st = read_frame_len(&want);
            if (st == 0) break;
            if (st < 0) {
                fprintf(stderr, "malformed frame length\n");
                printf("ERR malformed-frame\n"); fflush(stdout);
                continue;
            }
            if (want > (unsigned long)WUBU_MAX_FRAME) {
                fprintf(stderr, "frame too large: %lu bytes (max %u)\n", want, WUBU_MAX_FRAME);
                printf("ERR frame-too-large\n"); fflush(stdout);
                continue;
            }
            if ((size_t)want + 2u > cap) {
                char *nb = (char *)realloc(buf, (size_t)want + 2u);
                if (!nb) break;
                buf = nb;
                cap = (size_t)want + 2u;
            }
            if (fread(buf, 1, (size_t)want, stdin) != (size_t)want) {
                fprintf(stderr, "short frame\n");
                break;
            }
            const char *payload = buf;
            size_t pn = (size_t)want;
            char tag = 'D';
            if (serve_both) {
                if (want == 0) { printf("ERR empty-frame\n"); fflush(stdout); continue; }
                tag = buf[0];
                payload = buf + 1;
                pn = (size_t)want - 1u;
            }
            if (tag == 'E') {
                encode_reply(&t, payload, pn, count_only);
            } else if (tag == 'D' || tag == 'd') {
                /* 'D' streams (hold back an incomplete tail, one chunk per step); 'd' is a whole-list decode that must
                 * match HF's decode() exactly, replacement characters and all. One process has to do both: a generation
                 * loop wants chunks while a checker wants the batch answer for the same ids, and the two rules differ
                 * for ids that end mid-character. */
                char *text = NULL;
                const char *err = NULL;
                long tn = wubu_detok_frame(tab, n_tab, payload, pn, skip_special, (tag == 'D' && stream) ? &dstream : NULL,
                                           &text, &err);
                if (tn < 0) {
                    printf("ERR %s\n", err); fflush(stdout);
                } else {
                    emit_bytes(text, (size_t)tn);
                    free(text);
                }
            } else {
                printf("ERR unknown-tag\n"); fflush(stdout);
            }
        }
        free(buf);
        free(dstream.pend);
        free(tab);
        wubu_tok_tables_free(&t);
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
            encode_reply(&t, buf, (size_t)want, count_only);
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
            if (n_ids == WUBU_BPE_ERR_PATTERN)
                fprintf(stderr, "encode refused -- %s\n", wubu_bpe_unsupported_reason(&t));
            else if (n_ids == WUBU_BPE_ERR_CAP)
                fprintf(stderr, "encode failed: ids buffer too small (%zu ids for %zu bytes)\n", idcap, n);
            else fprintf(stderr, "encode failed: no id for a symbol (%ld)\n", n_ids);
            free(ids); free(text); return n_ids == WUBU_BPE_ERR_PATTERN ? 3 : 1;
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
