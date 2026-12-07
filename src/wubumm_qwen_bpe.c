/* wubumm_qwen_bpe.c — byte-level BPE tokenizer for Qwen3-VL (see wubumm_qwen_bpe.h).
 *
 * Scope: enough of the HuggingFace tokenizers contract to tokenise a plain English prompt the way the
 * reference text encoder does:
 *   - GPT-2 byte -> unicode mapping so every byte is a printable symbol
 *   - Qwen's pre-tokenisation classes (letters, single digits, punctuation runs, whitespace runs, with a
 *     leading space folded into the following word)
 *   - greedy lowest-rank merge over the merge table
 *   - vocab lookup to ids
 * Chat-template special tokens are NOT inserted; the caller decides what surrounds the prompt.
 */
#include "wubumm_qwen_bpe.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HASH_BUCKETS 262144u   /* power of two, > vocab size */

typedef struct {
    char *key;
    int value;
} hentry;

struct wubumm_bpe {
    hentry *vocab;            /* token string -> id */
    unsigned *vocab_used;
    hentry *merges;           /* "a\x01b" -> rank */
    unsigned *merge_used;
    char **id2tok;            /* id -> token string */
    int max_id;
};

/* ---------- hash helpers ---------- */

static uint64_t fnv1a(const char *s)
{
    uint64_t h = 1469598103934665603ULL;
    for (; *s; s++) { h ^= (unsigned char)*s; h *= 1099511628211ULL; }
    return h;
}

static int h_put(hentry *tab, unsigned *used, const char *key, int value, int overwrite)
{
    const uint64_t h = fnv1a(key);
    for (unsigned i = 0; i < HASH_BUCKETS; i++) {
        const unsigned idx = (unsigned)((h + i) & (HASH_BUCKETS - 1));
        if (!used[idx]) {
            used[idx] = 1;
            tab[idx].key = strdup(key);
            tab[idx].value = value;
            return 0;
        }
        if (strcmp(tab[idx].key, key) == 0) {
            if (overwrite) tab[idx].value = value;
            return 0;
        }
    }
    return -1;
}

static int h_get(hentry *tab, unsigned *used, const char *key)
{
    const uint64_t h = fnv1a(key);
    for (unsigned i = 0; i < HASH_BUCKETS; i++) {
        const unsigned idx = (unsigned)((h + i) & (HASH_BUCKETS - 1));
        if (!used[idx]) return -1;
        if (strcmp(tab[idx].key, key) == 0) return tab[idx].value;
    }
    return -1;
}

/* ---------- JSON scanning (only the two objects we need) ---------- */

/* Decodes a JSON string starting at *pp (which must point at the opening quote) into a fresh buffer.
 * Advances *pp past the closing quote. Returns NULL on malformed input. */
static char *json_string(const char **pp)
{
    const char *p = *pp;
    if (*p != '"') return NULL;
    p++;
    /* Exact-size allocation: cap by scanning to the closing quote first. The old
       strlen(p)+1 sized EVERY token's buffer by the rest of the file (~17 MB x 300k
       tokens of malloc/page-fault churn -- measured ~76 s of every encode). */
    const char *qscan = p;
    while (*qscan && *qscan != '"') { if (*qscan == '\\' && qscan[1]) qscan += 2; else qscan++; }
    size_t cap = (size_t)(qscan - p) + 1, n = 0;
    char *out = malloc(cap);
    if (!out) return NULL;
    while (*p && *p != '"') {
        unsigned char c = (unsigned char)*p;
        if (c == '\\') {
            p++;
            switch (*p) {
            case 'n': out[n++] = '\n'; p++; break;
            case 't': out[n++] = '\t'; p++; break;
            case 'r': out[n++] = '\r'; p++; break;
            case 'b': out[n++] = '\b'; p++; break;
            case 'f': out[n++] = '\f'; p++; break;
            case '/': out[n++] = '/';  p++; break;
            case '"': out[n++] = '"';  p++; break;
            case '\\': out[n++] = '\\'; p++; break;
            case 'u': {
                if (!p[1] || !p[2] || !p[3] || !p[4]) { free(out); return NULL; }
                char hex[5] = { p[1], p[2], p[3], p[4], 0 };
                unsigned cp = (unsigned)strtoul(hex, NULL, 16);
                p += 5;
                if (cp < 0x80) out[n++] = (char)cp;
                else if (cp < 0x800) { out[n++] = (char)(0xC0 | (cp >> 6)); out[n++] = (char)(0x80 | (cp & 0x3F)); }
                else { out[n++] = (char)(0xE0 | (cp >> 12)); out[n++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                       out[n++] = (char)(0x80 | (cp & 0x3F)); }
                break;
            }
            default: free(out); return NULL;
            }
        } else {
            out[n++] = (char)c;
            p++;
        }
    }
    if (*p != '"') { free(out); return NULL; }
    p++;
    out[n] = 0;
    *pp = p;
    return out;
}

static const char *skip_ws(const char *p)
{
    while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
    return p;
}

/* finds "name" followed by ':' and returns a pointer just past the colon */
static const char *find_key(const char *buf, const char *name)
{
    size_t nl = strlen(name);
    const char *p = buf;
    while ((p = strchr(p, '"')) != NULL) {
        if (strncmp(p + 1, name, nl) == 0 && p[1 + nl] == '"') {
            const char *q = skip_ws(p + 2 + nl);
            if (*q == ':') return skip_ws(q + 1);
        }
        p++;
    }
    return NULL;
}

/* ---------- load ---------- */

wubumm_bpe *wubumm_bpe_load(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    const long sz = ftell(f);
    rewind(f);
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); return NULL; }
    buf[sz] = 0;
    fclose(f);

    wubumm_bpe *b = calloc(1, sizeof *b);
    if (!b) { free(buf); return NULL; }
    b->vocab = calloc(HASH_BUCKETS, sizeof(hentry));
    b->vocab_used = calloc(HASH_BUCKETS, sizeof(unsigned));
    b->merges = calloc(HASH_BUCKETS, sizeof(hentry));
    b->merge_used = calloc(HASH_BUCKETS, sizeof(unsigned));
    if (!b->vocab || !b->vocab_used || !b->merges || !b->merge_used) goto fail;

    /* ---- vocab ---- */
    const char *p = find_key(buf, "vocab");
    if (!p || *p != '{') { fprintf(stderr, "bpe: no vocab object\n"); goto fail; }
    p = skip_ws(p + 1);
    int max_id = 0;
    while (*p && *p != '}') {
        char *tok = json_string(&p);
        if (!tok) { fprintf(stderr, "bpe: bad vocab key\n"); goto fail; }
        p = skip_ws(p);
        if (*p != ':') { fprintf(stderr, "bpe: bad vocab separator\n"); free(tok); goto fail; }
        p = skip_ws(p + 1);
        const int id = (int)strtol(p, (char **)&p, 10);
        if (h_put(b->vocab, b->vocab_used, tok, id, 0) != 0) {
            fprintf(stderr, "bpe: vocab hash full\n");
            free(tok);
            goto fail;
        }
        if (id > max_id) max_id = id;
        free(tok);
        p = skip_ws(p);
        if (*p == ',') p = skip_ws(p + 1);
    }
    b->max_id = max_id;
    b->id2tok = calloc((size_t)max_id + 1, sizeof(char *));
    if (!b->id2tok) goto fail;
    for (unsigned i = 0; i < HASH_BUCKETS; i++)
        if (b->vocab_used[i] && b->vocab[i].value >= 0 && b->vocab[i].value <= max_id)
            b->id2tok[b->vocab[i].value] = b->vocab[i].key;

    /* ---- merges ---- */
    p = find_key(buf, "merges");
    if (!p || *p != '[') { fprintf(stderr, "bpe: no merges array\n"); goto fail; }
    p = skip_ws(p + 1);
    int rank = 0;
    while (*p && *p != ']') {
        char *pair = json_string(&p);
        if (!pair) { fprintf(stderr, "bpe: bad merge entry\n"); goto fail; }
        /* "a b" -> key "a\x01b". Symbols never contain a space (byte-level mapping is space-free). */
        char *sp = strchr(pair, ' ');
        if (!sp) {
            /* newer tokenizers may nest as ["a","b"]; handle that shape too */
            free(pair);
            if (*p == '[') {
                p = skip_ws(p + 1);
                char *a = json_string(&p);
                p = skip_ws(p);
                if (*p == ',') p = skip_ws(p + 1);
                char *c = json_string(&p);
                p = skip_ws(p);
                if (*p == ']') p++;
                if (a && c) {
                    char key[512];
                    snprintf(key, sizeof key, "%s\x01%s", a, c);
                    h_put(b->merges, b->merge_used, key, rank++, 0);
                }
                free(a);
                free(c);
            }
        } else {
            *sp = '\x01';
            if (h_put(b->merges, b->merge_used, pair, rank++, 0) != 0) {
                fprintf(stderr, "bpe: merge hash full\n");
                free(pair);
                goto fail;
            }
            free(pair);
        }
        p = skip_ws(p);
        if (*p == ',') p = skip_ws(p + 1);
    }

    free(buf);
    printf("[BPE] loaded vocab=%d merges=%d\n", max_id + 1, rank);
    return b;

fail:
    free(buf);
    wubumm_bpe_free(b);
    return NULL;
}

void wubumm_bpe_free(wubumm_bpe *b)
{
    if (!b) return;
    if (b->vocab) {
        for (unsigned i = 0; i < HASH_BUCKETS; i++) if (b->vocab_used && b->vocab_used[i]) free(b->vocab[i].key);
        free(b->vocab);
    }
    if (b->merges) {
        for (unsigned i = 0; i < HASH_BUCKETS; i++) if (b->merge_used && b->merge_used[i]) free(b->merges[i].key);
        free(b->merges);
    }
    free(b->vocab_used);
    free(b->merge_used);
    free(b->id2tok);
    free(b);
}

const char *wubumm_bpe_token(wubumm_bpe *b, int id)
{
    if (!b || id < 0 || id > b->max_id) return NULL;
    return b->id2tok[id];
}

/* ---------- GPT-2 byte <-> unicode ---------- */

static int *g_bytes_to_uni(void)   /* returns 256 codepoints */
{
    static int table[256];
    static int built = 0;
    if (built) return table;
    int n = 0;
    for (int i = 0; i < 256; i++) {
        const int printable = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
        if (printable) table[i] = i;
    }
    for (int i = 0; i < 256; i++) {
        const int printable = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
        if (!printable) table[i] = 256 + n++;
    }
    built = 1;
    return table;
}

/* appends the UTF-8 encoding of `cp` */
static int put_utf8(char *dst, int n, unsigned cp)
{
    if (cp < 0x80) dst[n++] = (char)cp;
    else if (cp < 0x800) { dst[n++] = (char)(0xC0 | (cp >> 6)); dst[n++] = (char)(0x80 | (cp & 0x3F)); }
    else { dst[n++] = (char)(0xE0 | (cp >> 12)); dst[n++] = (char)(0x80 | ((cp >> 6) & 0x3F)); dst[n++] = (char)(0x80 | (cp & 0x3F)); }
    return n;
}

/* ---------- pre-tokenisation ---------- */

static int is_letter(unsigned char c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80;   /* non-ASCII: treat as letter */
}
static int is_digit(unsigned char c) { return c >= '0' && c <= '9'; }
static int is_space(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

/* encodes one pre-token chunk into ids (byte-level symbols + merges + vocab lookup) */
static int encode_chunk(wubumm_bpe *b, const char *chunk, int len, int *ids, int max_ids)
{
    const int *b2u = g_bytes_to_uni();
    /* symbol list: each symbol is a short byte-level string */
    char **sym = malloc((size_t)len * sizeof(char *));
    int nsym = 0;
    if (!sym) return -1;
    for (int i = 0; i < len; i++) {
        char tmp[8];
        const int n = put_utf8(tmp, 0, (unsigned)b2u[(unsigned char)chunk[i]]);
        tmp[n] = 0;
        sym[nsym++] = strdup(tmp);
    }

    for (;;) {
        int best = -1, best_rank = 0x7fffffff;
        char key[1024];
        for (int i = 0; i + 1 < nsym; i++) {
            key[0] = 0;
            strcat(key, sym[i]);
            strcat(key, "\x01");
            strcat(key, sym[i + 1]);
            const int r = h_get(b->merges, b->merge_used, key);
            if (r >= 0 && r < best_rank) { best_rank = r; best = i; }
        }
        if (best < 0) break;
        /* merge exactly one pair, then rescan: merging every occurrence against stale pointers is a
         * use-after-free and silently truncates words (it cost "golden" -> "Ġg"). */
        {
            char *joined = malloc(strlen(sym[best]) + strlen(sym[best + 1]) + 1);
            if (!joined) break;
            strcpy(joined, sym[best]);
            strcat(joined, sym[best + 1]);
            free(sym[best]);
            free(sym[best + 1]);
            sym[best] = joined;
            memmove(&sym[best + 1], &sym[best + 2], (size_t)(nsym - best - 2) * sizeof(char *));
            nsym--;
        }
    }

    int n = 0;
    for (int i = 0; i < nsym; i++) {
        const int id = h_get(b->vocab, b->vocab_used, sym[i]);
        if (id < 0) {
            /* out-of-vocab symbol: skip it rather than emit a wrong id */
            fprintf(stderr, "bpe: OOV symbol '%s'\n", sym[i]);
        } else if (n < max_ids) {
            ids[n++] = id;
        }
        free(sym[i]);
    }
    free(sym);
    return n;
}

int wubumm_bpe_encode(wubumm_bpe *b, const char *text, int *ids, int max_ids)
{
    if (!b || !text || !ids || max_ids <= 0) return -1;
    const char *p = text;
    int n = 0;
    while (*p && n < max_ids) {
        const char *start;
        int len;
        if (is_space((unsigned char)*p)) {
            /* a single space directly before a letter belongs to the following word (GPT-2 rule) */
            if (*p == ' ' && is_letter((unsigned char)p[1])) {
                start = p;
                const char *q = p + 1;
                while (is_letter((unsigned char)*q)) q++;
                len = (int)(q - p);
            } else {
                start = p;
                const char *q = p;
                while (is_space((unsigned char)*q)) q++;
                len = (int)(q - p);
            }
        } else if (is_letter((unsigned char)*p)) {
            start = p;
            const char *q = p;
            while (is_letter((unsigned char)*q)) q++;
            len = (int)(q - p);
        } else if (is_digit((unsigned char)*p)) {
            start = p;
            len = 1;
        } else {
            start = p;
            const char *q = p;
            while (*q && !is_space((unsigned char)*q) && !is_letter((unsigned char)*q) && !is_digit((unsigned char)*q)) q++;
            while (*q == '\n' || *q == '\r') q++;
            len = (int)(q - p);
            if (len <= 0) len = 1;
        }
        const int got = encode_chunk(b, start, len, ids + n, max_ids - n);
        if (got < 0) return -1;
        n += got;
        p = start + len;
    }
    return n;
}
