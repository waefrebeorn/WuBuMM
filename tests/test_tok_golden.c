/* test_tok_golden.c — the tokenizer port's acceptance gate.
 *
 * Loads build/tok_golden.tsv (built from knowledge/wubumm/golden/qwen_tok_golden.json, which holds ids produced by the
 * shipped HF tokenizer) and checks the C11 splitter + BPE against every case, id for id.
 *
 * build: gcc -O2 -std=c11 -I src tests/test_tok_golden.c -o build/test_tok_golden.exe
 * prep : python tools/dump_tok_golden_tsv.py
 * run  : ./build/test_tok_golden.exe <tokenizer.json> [build/tok_golden.tsv]
 *
 * Ids are integers: a case either matches element for element or it fails. Exit 0 only if all pass.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "wubu_bpe.h"

static char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    if (sz < 0) { fclose(f); return NULL; }
    char *b = (char *)malloc((size_t)sz + 1u);
    if (!b) { fclose(f); return NULL; }
    size_t got = fread(b, 1, (size_t)sz, f);
    fclose(f);
    b[got] = 0;
    *n = got;
    return b;
}

static void unescape(char *s) {
    char *w = s;
    for (char *r = s; *r; r++) {
        if (*r != '\\') { *w++ = *r; continue; }
        r++;
        switch (*r) {
            case 'n': *w++ = '\n'; break;
            case 'r': *w++ = '\r'; break;
            case 't': *w++ = '\t'; break;
            case '\\': *w++ = '\\'; break;
            default: *w++ = *r; break;
        }
    }
    *w = 0;
}

/* tools/efence_win32.c (guard-page allocator) exports this: blocks already live when main starts are CRT startup
 * noise on a statically linked mingw CRT, not our leaks. Weak so normal builds link without the checker. */
extern void efence_ignore_startup(void) __attribute__((weak));

int main(int argc, char **argv) {
    if (efence_ignore_startup) efence_ignore_startup();
    if (argc < 2) { fprintf(stderr, "usage: %s <tokenizer.json> [golden.tsv]\n", argv[0]); return 2; }
    const char *tsv_path = (argc > 2) ? argv[2] : "build/tok_golden.tsv";

    size_t jlen = 0;
    char *json = slurp(argv[1], &jlen);
    if (!json) { fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }

    wubu_tok_tables t;
    if (wubu_tok_load(&t, json, jlen) != 0) { fprintf(stderr, "tokenizer load failed\n"); return 1; }

    FILE *f = fopen(tsv_path, "r");
    if (!f) { fprintf(stderr, "cannot read %s\n", tsv_path); return 2; }

    static char line[65536];
    int cases = 0, passed = 0;
    while (fgets(line, sizeof line, f)) {
        size_t L = strlen(line);
        while (L && (line[L - 1] == '\n' || line[L - 1] == '\r')) line[--L] = 0;
        if (!L) continue;

        char *kind = line;
        char *t1 = strchr(kind, '\t');
        if (!t1) continue;
        *t1++ = 0;
        int n_expected = atoi(t1);
        char *t2 = strchr(t1, '\t');
        if (!t2) continue;
        *t2++ = 0;
        char *ids_field = t2;
        char *t3 = strchr(ids_field, '\t');
        if (!t3) continue;
        *t3++ = 0;
        char *prompt = t3;
        unescape(prompt);

        static int32_t expected[8192];
        if (n_expected > (int)(sizeof expected / sizeof expected[0])) { printf("  %s: too many ids\n", kind); continue; }
        {
            int n = 0;
            char *p = ids_field;
            while (*p && n < n_expected) { expected[n++] = (int32_t)strtol(p, &p, 10); while (*p == ' ') p++; }
            if (n != n_expected) { printf("  %s: golden line truncated (%d of %d)\n", kind, n, n_expected); cases++; continue; }
        }

        /* sized by the derived worst case, not a fixed 8192: NFC expansion can exceed one id per input byte */
        size_t idcap = wubu_bpe_max_ids(strlen(prompt));
        int32_t *got = (int32_t *)malloc(idcap * sizeof *got);
        if (!got) { printf("TOK GOLDEN: FAIL (alloc)\n"); return 1; }
        long n_got = wubu_bpe_encode(&t, prompt, strlen(prompt), got, idcap);
        cases++;
        if (n_got < 0) { printf("  %-8s FAIL  encode error (%ld)\n", kind, n_got); free(got); continue; }

        int ok = (n_got == n_expected);
        long first = -1;
        for (int i = 0; ok && i < n_expected; i++)
            if (got[i] != expected[i]) { ok = 0; first = i; }
        if (ok) { passed++; printf("  %-8s PASS  %2d ids  %s\n", kind, n_expected, prompt); }
        else {
            printf("  %-8s FAIL  got %ld ids, want %d%s", kind, n_got, n_expected,
                   first >= 0 ? "  first mismatch at " : "\n");
            if (first >= 0) printf("%ld (got %d want %d)\n", first, got[first], expected[first]);
            if (n_got != n_expected) {
                printf("           got :");
                for (long i = 0; i < n_got && i < 24; i++) printf(" %d", got[i]);
                printf("\n           want:");
                for (int i = 0; i < n_expected && i < 24; i++) printf(" %d", expected[i]);
                printf("\n");
            }
        }
        free(got);
    }
    fclose(f);
    wubu_tok_tables_free(&t);
    free(json);

    printf("TOK GOLDEN: %d/%d cases\n", passed, cases);
    printf(passed == cases && cases > 0 ? "TOK GOLDEN: OK\n" : "TOK GOLDEN: FAIL\n");
    return (passed == cases && cases > 0) ? 0 : 1;
}
