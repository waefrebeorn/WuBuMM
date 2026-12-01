/* test_tok_json.c — load the real tokenizer.json with src/wubu_tok_json.h and dump everything it parsed.
 *
 * build: gcc -O2 -std=c11 -I src tests/test_tok_json.c -o build/test_tok_json.exe
 * run  : ./build/test_tok_json.exe <tokenizer.json> [outdir]
 *
 * Writes <outdir>/vocab_dump.txt ("key\tid") and <outdir>/merges_dump.txt ("rank\tmerge"), then exit code 0 only if the
 * maps are non-empty. The exactness check is done by tools/check_tok_json.py, which diffs these dumps against the file's
 * own JSON read a second way (Python's json module) — a set comparison, not a count comparison.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "wubu_tok_json.h"

static char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) { free(buf); return NULL; }
    buf[got] = 0;
    *n = got;
    return buf;
}

/* Map internals are private, but walking slots is legitimate for a dump tool: it is the storage layout of this header. */
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <tokenizer.json> [outdir]\n", argv[0]); return 2; }
    const char *outdir = (argc > 2) ? argv[2] : "build";

    size_t len = 0;
    char *json = slurp(argv[1], &len);
    if (!json) { fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
    printf("file: %s (%zu bytes)\n", argv[1], len);

    wubu_tok_tables t;
    if (wubu_tok_load(&t, json, len) != 0) { fprintf(stderr, "wubu_tok_load failed\n"); free(json); return 1; }
    printf("parsed: %u vocab entries, %u merges\n", t.n_vocab, t.n_merges);

    char vpath[1024], mpath[1024];
    snprintf(vpath, sizeof vpath, "%s/vocab_dump.txt", outdir);
    snprintf(mpath, sizeof mpath, "%s/merges_dump.txt", outdir);

    FILE *fv = fopen(vpath, "wb");
    FILE *fm = fopen(mpath, "wb");
    if (!fv || !fm) { fprintf(stderr, "cannot write dumps\n"); free(json); return 2; }

    unsigned long written = 0;
    for (uint32_t i = 0; i <= t.vocab.mask; i++) {
        const wubu_tok_kv *s = &t.vocab.slots[i];
        if (!s->key) continue;
        fwrite(s->key, 1, s->klen, fv);
        fprintf(fv, "\t%d\n", s->val);
        written++;
    }
    fclose(fv);
    unsigned long mwritten = 0;
    for (uint32_t i = 0; i <= t.merges.mask; i++) {
        const wubu_tok_kv *s = &t.merges.slots[i];
        if (!s->key) continue;
        fprintf(fm, "%d\t", s->val);
        fwrite(s->key, 1, s->klen, fm);
        fputc('\n', fm);
        mwritten++;
    }
    fclose(fm);

    printf("dumped: %lu vocab rows -> %s, %lu merge rows -> %s\n", written, vpath, mwritten, mpath);

    /* spot checks the port will rely on immediately */
    const char *probe[] = {"hello", "Ġhello", " the", "▁"};
    for (unsigned i = 0; i < sizeof probe / sizeof probe[0]; i++) {
        int32_t id = -1;
        if (wubu_tok_map_get(&t.vocab, probe[i], (uint32_t)strlen(probe[i]), &id) == 0) printf("  vocab[%s] = %d\n", probe[i], id);
        else printf("  vocab[%s] = <absent>\n", probe[i]);
    }

    int ok = (written == t.n_vocab) && (mwritten == t.n_merges) && written > 0u;
    printf(ok ? "TOK JSON: OK\n" : "TOK JSON: FAIL\n");
    wubu_tok_tables_free(&t);
    free(json);
    return ok ? 0 : 1;
}
