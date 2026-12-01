/* wubu_tok_json.h — minimal reader for the two structures the Qwen tokenizer needs out of tokenizer.json.
 *
 * Scope is deliberately narrow: find `"model"`'s `"vocab"` object (token string -> id) and its `"merges"` array
 * (rank = index). No general JSON support, no DOM, no allocation per node: strings are decoded once into an arena and
 * the maps hold pointers into it.
 *
 * Bounded by the caller's buffer, so a malformed file yields a NULL return rather than a walk off the end.
 */
#ifndef WUBU_TOK_JSON_H
#define WUBU_TOK_JSON_H

#include <stdint.h>

/* Header-only: a unit that uses the loader must not warn about helpers another unit uses. */
#if defined(__GNUC__)
#define WUBU_TOK_UNUSED __attribute__((unused))
#else
#define WUBU_TOK_UNUSED
#endif
#include <stdlib.h>
#include <string.h>
#include <string.h>

typedef struct wubu_tok_arena_chunk {
    struct wubu_tok_arena_chunk *next;
    size_t used, cap;
    char data[];
} wubu_tok_arena_chunk;

typedef struct { wubu_tok_arena_chunk *head; } wubu_tok_arena;

typedef struct {
    const char *key;
    uint32_t klen;
    int32_t val;
} wubu_tok_kv;

typedef struct {
    wubu_tok_kv *slots;
    uint32_t mask, n;
} wubu_tok_map;

/* Added tokens are matched on the raw text before normalization, and are not in model.vocab. */
/* `special` mirrors the file's own flag. It is NOT derivable from the name: this vocabulary has 26 added tokens and only
 * 14 are special, so skipping "everything added" would drop <tool_call> and <|fim_prefix|> that HF keeps. */
typedef struct { const char *s; uint32_t len; int32_t id; uint8_t special; } wubu_tok_added;

typedef struct {
    wubu_tok_map vocab;    /* token string -> id */
    wubu_tok_map merges;   /* "left\x01right" -> rank */
    uint32_t n_vocab, n_merges;
    wubu_tok_added *added; /* sorted longest first, so the first match at a position is the longest */
    uint32_t n_added;
    wubu_tok_arena arena;
    /* What the file's normalizer and pre-tokenizer actually are, read from the JSON rather than assumed. This encoder
     * implements exactly one combination -- NFC + Qwen's Split regex -- and refuses the rest instead of silently applying
     * Qwen's rules to a vocabulary that does not use them. GPT-2 proves the failure is silent and plausible otherwise:
     * its file loads fine and '1234567890' comes back as ten single-digit ids because Qwen's rule is \p{N}, one digit at
     * a time, while GPT-2 groups \w+ and merges. Wrong ids that look like real ids are worse than an error. */
    int norm_kind;   /* 0 = never classified, 1 = NFC, 2 = absent, 3 = some other normalizer */
    int pretok_kind; /* 0 = never classified, 1 = Qwen Split regex, 2 = ByteLevel's own regex, 3 = unrecognised */
    /* 1 when no added token asks for lstrip/rstrip/single_word/normalized handling. This vocabulary has 26 added tokens and
     * not one of them sets a flag, so ignoring the flags is correct here -- but a file that does set one would be matched
     * differently and must be refused rather than matched our way. */
    int added_simple;
    /* `normalized: true` on an added token means "match it against normalized text". With no normalizer that is inert; with
     * NFC it changes what matches, and this matcher compares raw text. GPT-2's <|endoftext|> declares it, Qwen's 26 do not. */
    int added_normalized;
} wubu_tok_tables;

static void *wubu_tok_alloc(wubu_tok_arena *a, size_t n) {
    n = (n + 15u) & ~(size_t)15u;
    wubu_tok_arena_chunk *c = a->head;
    if (!c || c->cap - c->used < n) {
        size_t cap = (n > 65536u) ? n : 65536u;
        c = (wubu_tok_arena_chunk *)malloc(sizeof(*c) + cap);
        if (!c) return NULL;
        c->next = a->head;
        c->used = 0;
        c->cap = cap;
        a->head = c;
    }
    void *p = c->data + c->used;
    c->used += n;
    return p;
}

static void wubu_tok_arena_free(wubu_tok_arena *a) {
    wubu_tok_arena_chunk *c = a->head;
    while (c) { wubu_tok_arena_chunk *n = c->next; free(c); c = n; }
    a->head = NULL;
}

static uint32_t wubu_tok_hash(const char *s, uint32_t n) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < n; i++) { h ^= (unsigned char)s[i]; h *= 16777619u; }
    return h ? h : 1u;
}

static int wubu_tok_map_init(wubu_tok_map *m, uint32_t cap_pow2) {
    m->slots = (wubu_tok_kv *)calloc(cap_pow2, sizeof *m->slots);
    if (!m->slots) return -1;
    m->mask = cap_pow2 - 1u;
    m->n = 0;
    return 0;
}

static void wubu_tok_map_free(wubu_tok_map *m) { free(m->slots); m->slots = NULL; m->n = 0; m->mask = 0; }

/* Inserts without growing: callers size the table from a first pass, so a full table is a bug and returns -1. */
static int wubu_tok_map_put(wubu_tok_map *m, const char *k, uint32_t klen, int32_t v) {
    uint32_t i = wubu_tok_hash(k, klen) & m->mask;
    for (uint32_t probes = 0; probes <= m->mask; probes++) {
        wubu_tok_kv *s = &m->slots[i];
        if (!s->key) { s->key = k; s->klen = klen; s->val = v; m->n++; return 0; }
        if (s->klen == klen && memcmp(s->key, k, klen) == 0) { s->val = v; return 0; }
        i = (i + 1u) & m->mask;
    }
    return -1;
}

static WUBU_TOK_UNUSED int wubu_tok_map_get(const wubu_tok_map *m, const char *k, uint32_t klen, int32_t *out) {
    if (!m->slots) return -1;
    uint32_t i = wubu_tok_hash(k, klen) & m->mask;
    for (uint32_t probes = 0; probes <= m->mask; probes++) {
        const wubu_tok_kv *s = &m->slots[i];
        if (!s->key) return -1;
        if (s->klen == klen && memcmp(s->key, k, klen) == 0) { if (out) *out = s->val; return 0; }
        i = (i + 1u) & m->mask;
    }
    return -1;
}

/* ---- scanner ------------------------------------------------------------------------------------------------ */

static const char *wubu_tok_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

/* Parses a JSON string starting at *pp (which must point at '"'), decodes escapes into the arena.
 * Advances *pp past the closing quote. Returns NULL on malformed input. */
static const char *wubu_tok_read_string(const char **pp, const char *end, wubu_tok_arena *a, uint32_t *out_len) {
    const char *p = *pp;
    if (p >= end || *p != '"') return NULL;
    p++;
    /* Decode into an upper-bounded scratch: decoded length never exceeds the raw span. */
    const char *raw_start = p;
    const char *q = p;
    int escapes = 0;
    while (q < end && *q != '"') { if (*q == '\\') { escapes = 1; q++; } q++; }
    if (q >= end) return NULL;
    uint32_t raw_len = (uint32_t)(q - p);
    char *dst = (char *)wubu_tok_alloc(a, (size_t)raw_len + 1u);
    if (!dst) return NULL;
    uint32_t o = 0;
    if (!escapes) {
        memcpy(dst, raw_start, raw_len);
        o = raw_len;
    } else {
        for (const char *r = raw_start; r < q; r++) {
            if (*r != '\\') { dst[o++] = *r; continue; }
            r++;
            if (r >= q) return NULL;
            switch (*r) {
                case '"': dst[o++] = '"'; break;
                case '\\': dst[o++] = '\\'; break;
                case '/': dst[o++] = '/'; break;
                case 'b': dst[o++] = '\b'; break;
                case 'f': dst[o++] = '\f'; break;
                case 'n': dst[o++] = '\n'; break;
                case 'r': dst[o++] = '\r'; break;
                case 't': dst[o++] = '\t'; break;
                case 'u': {
                    if (q - r < 5) return NULL;
                    unsigned v = 0;
                    for (int k = 1; k <= 4; k++) {
                        char c = r[k];
                        v <<= 4;
                        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
                        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
                        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
                        else return NULL;
                    }
                    r += 4;
                    if (v < 0x80u) dst[o++] = (char)v;
                    else if (v < 0x800u) { dst[o++] = (char)(0xC0 | (v >> 6)); dst[o++] = (char)(0x80 | (v & 0x3F)); }
                    else { dst[o++] = (char)(0xE0 | (v >> 12)); dst[o++] = (char)(0x80 | ((v >> 6) & 0x3F)); dst[o++] = (char)(0x80 | (v & 0x3F)); }
                    break;
                }
                default: return NULL;
            }
        }
    }
    dst[o] = 0;
    *out_len = o;
    *pp = q + 1;
    return dst;
}

/* Finds the value of `key` inside the object that starts at `obj_start` (pointing at '{'), at that object's own depth.
 * Returns pointer to the value, or NULL. */
static const char *wubu_tok_find_key(const char *obj_start, const char *end, const char *key, wubu_tok_arena *a) {
    uint32_t want = (uint32_t)strlen(key);
    const char *p = obj_start;
    if (p >= end || *p != '{') return NULL;
    p++;
    for (;;) {
        p = wubu_tok_skip_ws(p, end);
        if (p >= end) return NULL;
        if (*p == '}') return NULL;
        uint32_t klen = 0;
        const char *k = wubu_tok_read_string(&p, end, a, &klen);
        if (!k) return NULL;
        p = wubu_tok_skip_ws(p, end);
        if (p >= end || *p != ':') return NULL;
        p = wubu_tok_skip_ws(p + 1, end);
        if (klen == want && memcmp(k, key, want) == 0) return p;
        /* skip this value */
        int depth = 0, in_str = 0;
        while (p < end) {
            char c = *p;
            if (in_str) {
                if (c == '\\') { p++; if (p >= end) return NULL; }
                else if (c == '"') in_str = 0;
            } else if (c == '"') in_str = 1;
            else if (c == '{' || c == '[') depth++;
            else if (c == '}' || c == ']') { if (depth == 0) return NULL; if (--depth == 0) { p++; break; } }
            else if (c == ',' && depth == 0) break;
            p++;
        }
        p = wubu_tok_skip_ws(p, end);
        if (p < end && *p == ',') { p++; continue; }
        return NULL;
    }
}

/* Skips one JSON value starting at p. Returns pointer past it, or NULL. */
static const char *wubu_tok_skip_value(const char *p, const char *end) {
    p = wubu_tok_skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') { int esc = 0; p++; while (p < end && (*p != '"' || esc)) { esc = (!esc && *p == '\\'); if (!esc) {} p++; } return (p < end) ? p + 1 : NULL; }
    if (*p == '{' || *p == '[') {
        int depth = 0, in_str = 0;
        while (p < end) {
            char c = *p;
            if (in_str) { if (c == '\\') p++; else if (c == '"') in_str = 0; }
            else if (c == '"') in_str = 1;
            else if (c == '{' || c == '[') depth++;
            else if (c == '}' || c == ']') { if (--depth == 0) return p + 1; }
            p++;
        }
        return NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']') p++;
    return p;
}

/* HF "merges" entries come in two shapes and both have to load: the legacy one-string form "left right", and -- since
 * tokenizers 0.20 -- a two-element array ["left","right"], which is what every tokenizer.json produced today contains.
 * Rejecting the array form means the C port cannot read a freshly converted vocabulary at all. Both are normalised to the
 * same key the BPE loop looks up: left, one space, right. */
static const char *wubu_tok_read_merge(const char **pp, const char *end, wubu_tok_arena *a, uint32_t *out_len) {
    const char *p = wubu_tok_skip_ws(*pp, end);
    if (p < end && *p == '"') return wubu_tok_read_string(pp, end, a, out_len);
    if (p >= end || *p != '[') return NULL;
    p++; /* the string reader wants the cursor on the quote */
    p = wubu_tok_skip_ws(p, end);
    uint32_t ll = 0, rl = 0;
    const char *l = wubu_tok_read_string(&p, end, a, &ll);
    if (!l) return NULL;
    p = wubu_tok_skip_ws(p, end);
    if (p < end && *p == ',') p++;
    p = wubu_tok_skip_ws(p, end); /* tokenizers pretty output puts a space after the comma */
    const char *r = wubu_tok_read_string(&p, end, a, &rl);
    if (!r) return NULL;
    p = wubu_tok_skip_ws(p, end);
    if (p < end && *p == ']') p++;
    char *k = (char *)wubu_tok_alloc(a, (size_t)ll + 1u + rl);
    if (!k) return NULL;
    memcpy(k, l, ll);
    k[ll] = ' ';
    memcpy(k + ll + 1u, r, rl);
    *pp = p;
    *out_len = ll + 1u + rl;
    return k;
}

/* Loads model.vocab and model.merges. Returns 0 on success. */
/* Bounded substring search: the JSON buffer is exactly `len` bytes, so nothing here may rely on a NUL terminator. */
static const char *wubu_tok_find(const char *hay, size_t n, const char *needle) {
    size_t k = strlen(needle);
    if (k == 0 || k > n) return NULL;
    for (size_t i = 0; i + k <= n; i++)
        if (!memcmp(hay + i, needle, k)) return hay + i;
    return NULL;
}

/* Classifies what the file declares. Every scan is bounded to its own field: an unbounded search found the letters "NF"
 * inside GPT-2's 50k-entry vocabulary and concluded the file had a normalizer it does not, which refused a vocabulary that
 * works. Windows end at the next top-level key, so vocabulary content can never influence the verdict. */
static size_t wubu_tok_span(const char *at, size_t left, const char *stop_key) {
    const char *stop = wubu_tok_find(at, left, stop_key);
    if (stop) return (size_t)(stop - at);
    return left < 4096u ? left : 4096u;
}

static void wubu_tok_classify(wubu_tok_tables *t, const char *json, size_t len) {
    /* 0 is reserved for "never classified": tables built in memory by the golden tests never went through a file and must
     * stay usable, while anything a file declares is classified strictly. Absent means unsupported, not unknown-safe. */
    t->norm_kind = 2;
    t->pretok_kind = 3;
    const char *nm = wubu_tok_find(json, len, "\"normalizer\"");
    if (nm) {
        size_t left = len - (size_t)(nm - json);
        left = wubu_tok_span(nm, left, "\"pre_tokenizer\"");
        if (wubu_tok_find(nm, left, "\"NFC\"")) t->norm_kind = 1;        /* implemented */
        else if (wubu_tok_find(nm, left, "\"NF")) t->norm_kind = 3;      /* NFD/NFKC/NFKD: a different rule */
        else t->norm_kind = 2;                                           /* null or absent */
    }
    const char *pt = wubu_tok_find(json, len, "\"pre_tokenizer\"");
    if (pt) {
        size_t pleft = wubu_tok_span(pt, len - (size_t)(pt - json), "\"post_processor\"");
        const char *split = wubu_tok_find(pt, pleft, "\"Split\"");
        const char *bytelevel = wubu_tok_find(pt, pleft, "\"ByteLevel\"");
        /* In the file each regex backslash is JSON-escaped, so the bytes are \\p{L}; accept the unescaped form too. */
        const char *pl = wubu_tok_find(pt, pleft, "\\\\p{L}") ? wubu_tok_find(pt, pleft, "\\\\p{L}")
                                                             : wubu_tok_find(pt, pleft, "\\p{L}");
        const char *pn = wubu_tok_find(pt, pleft, "\\\\p{N}") ? wubu_tok_find(pt, pleft, "\\\\p{N}")
                                                             : wubu_tok_find(pt, pleft, "\\p{N}");
        if (split && pl && pn) t->pretok_kind = 1;
        else if (bytelevel) t->pretok_kind = 2;
    }

    /* The added-token flags, scanned only inside their own array. */
    const char *at = wubu_tok_find(json, len, "\"added_tokens\"");
    size_t alen = 0;
    if (at) {
        alen = len - (size_t)(at - json);
        alen = wubu_tok_span(at, alen, "\"normalizer\"");
        if (!wubu_tok_find(at, alen, "\"normalizer\"")) alen = wubu_tok_span(at, alen, "\"model\"");
    }
    t->added_simple = 1;
    static const char *const flagged[] = {"\"lstrip\": true", "\"rstrip\": true", "\"single_word\": true",
                                         "\"lstrip\":true", "\"rstrip\":true", "\"single_word\":true"};
    if (at)
        for (size_t i = 0; i < sizeof flagged / sizeof *flagged; i++)
            if (wubu_tok_find(at, alen, flagged[i])) t->added_simple = 0;
    t->added_normalized = (at && (wubu_tok_find(at, alen, "\"normalized\": true") ||
                                  wubu_tok_find(at, alen, "\"normalized\":true")))
                              ? 1
                              : 0;
}

static WUBU_TOK_UNUSED int wubu_tok_load(wubu_tok_tables *t, const char *json, size_t len) {
    memset(t, 0, sizeof *t);
    const char *end = json + len;
    const char *model = wubu_tok_find_key(json, end, "model", &t->arena);
    if (!model) return -1;
    const char *vocab = wubu_tok_find_key(model, end, "vocab", &t->arena);
    const char *merges = wubu_tok_find_key(model, end, "merges", &t->arena);
    if (!vocab || *vocab != '{' || !merges || *merges != '[') return -1;

    /* pass 1: count entries */
    uint32_t nv = 0;
    for (const char *p = vocab + 1;;) {
        p = wubu_tok_skip_ws(p, end);
        if (p >= end) return -1;
        if (*p == '}') break;
        uint32_t kl = 0;
        if (!wubu_tok_read_string(&p, end, &t->arena, &kl)) return -1;
        p = wubu_tok_skip_ws(p, end);
        if (p >= end || *p != ':') return -1;
        p = wubu_tok_skip_ws(p + 1, end);
        while (p < end && *p != ',' && *p != '}') p++;
        nv++;
        p = wubu_tok_skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    uint32_t nm = 0;
    for (const char *p = merges + 1;;) {
        p = wubu_tok_skip_ws(p, end);
        if (p >= end) return -1;
        if (*p == ']') break;
        uint32_t sl = 0;
        if (!wubu_tok_read_merge(&p, end, &t->arena, &sl)) return -1;
        nm++;
        p = wubu_tok_skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }

    uint32_t cap = 1u;
    while (cap < nv * 2u) cap <<= 1;
    if (wubu_tok_map_init(&t->vocab, cap)) return -1;
    cap = 1u;
    while (cap < nm * 2u) cap <<= 1;
    if (wubu_tok_map_init(&t->merges, cap)) return -1;

    /* pass 2: fill vocab */
    for (const char *p = vocab + 1;;) {
        p = wubu_tok_skip_ws(p, end);
        if (*p == '}') break;
        uint32_t kl = 0;
        const char *k = wubu_tok_read_string(&p, end, &t->arena, &kl);
        if (!k) return -1;
        p = wubu_tok_skip_ws(p, end);
        p = wubu_tok_skip_ws(p + 1, end);
        long id = strtol(p, (char **)&p, 10);
        if (wubu_tok_map_put(&t->vocab, k, kl, (int32_t)id)) return -1;
        p = wubu_tok_skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    /* pass 2: fill merges, joined with 0x01 so the pair is one key */
    uint32_t rank = 0;
    for (const char *p = merges + 1;;) {
        p = wubu_tok_skip_ws(p, end);
        if (*p == ']') break;
        uint32_t sl = 0;
        const char *s = wubu_tok_read_merge(&p, end, &t->arena, &sl);
        if (!s) return -1;
        /* Both input shapes are normalised to "left right" by wubu_tok_read_merge, which is the key the BPE loop builds. */
        if (wubu_tok_map_put(&t->merges, s, sl, (int32_t)rank++)) return -1;
        p = wubu_tok_skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    t->n_vocab = nv;
    t->n_merges = nm;

    /* added_tokens: ids above the model vocabulary, extracted from raw text ahead of normalization */
    const char *added = wubu_tok_find_key(json, end, "added_tokens", &t->arena);
    t->added = NULL;
    t->n_added = 0;
    if (added && *added == '[') {
        uint32_t na = 0;
        for (const char *p = added + 1;;) {
            p = wubu_tok_skip_ws(p, end);
            if (p >= end) return -1;
            if (*p == ']') break;
            const char *nx = wubu_tok_skip_value(p, end);
            if (!nx) return -1;
            p = nx;
            na++;
            p = wubu_tok_skip_ws(p, end);
            if (p < end && *p == ',') p++;
        }
        if (na) {
            t->added = (wubu_tok_added *)calloc(na, sizeof *t->added);
            if (!t->added) return -1;
            uint32_t k = 0;
            for (const char *p = added + 1; k < na;) {
                p = wubu_tok_skip_ws(p, end);
                if (p >= end || *p == ']') break;
                if (*p != '{') return -1;
                const char *obj = p;
                const char *content = wubu_tok_find_key(obj, end, "content", &t->arena);
                const char *idv = wubu_tok_find_key(obj, end, "id", &t->arena);
                const char *spv = wubu_tok_find_key(obj, end, "special", &t->arena);
                if (content && *content == '"' && idv) {
                    uint32_t sl = 0;
                    const char *cp2 = content;
                    const char *str = wubu_tok_read_string(&cp2, end, &t->arena, &sl);
                    if (!str) return -1;
                    t->added[k].s = str;
                    t->added[k].len = sl;
                    t->added[k].id = (int32_t)strtol(idv, NULL, 10);
                    t->added[k].special = (spv && *spv == 't') ? 1u : 0u; /* "true" vs "false" */
                    k++;
                }
                const char *nx = wubu_tok_skip_value(obj, end);
                if (!nx) return -1;
                p = nx;
                p = wubu_tok_skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }
            t->n_added = k;
            for (uint32_t a = 0; a < t->n_added; a++) {          /* longest first */
                uint32_t best = a;
                for (uint32_t b = a + 1; b < t->n_added; b++)
                    if (t->added[b].len > t->added[best].len) best = b;
                if (best != a) { wubu_tok_added tmp = t->added[a]; t->added[a] = t->added[best]; t->added[best] = tmp; }
            }
        }
    }
    wubu_tok_classify(t, json, len);
    return 0;
}

static WUBU_TOK_UNUSED void wubu_tok_tables_free(wubu_tok_tables *t) {
    free(t->added);
    t->added = NULL;
    t->n_added = 0;
    wubu_tok_map_free(&t->vocab);
    wubu_tok_map_free(&t->merges);
    wubu_tok_arena_free(&t->arena);
}

#endif /* WUBU_TOK_JSON_H */
