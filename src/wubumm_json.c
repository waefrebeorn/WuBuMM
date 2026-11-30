/* wubumm_json.c — see wubumm_json.h. A recursive-descent JSON reader with a document arena. */
#include "wubumm_json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ARENA_CHUNK (1u << 16)

typedef struct {
    wjson_doc *doc;
    const char *p;
    const char *end;
    const char *start;
    int depth;
} P;

static void set_err(P *p, const char *msg) {
    if (p->doc->error[0]) return;                 /* keep the first error: it is the cause */
    p->doc->error_offset = (size_t)(p->p - p->start);
    snprintf(p->doc->error, sizeof(p->doc->error), "%s at byte %zu", msg, p->doc->error_offset);
}

static void *arena_alloc(P *p, size_t n) {
    wjson_doc *d = p->doc;
    n = (n + 15u) & ~(size_t)15u;
    if (d->arena_len + n > d->arena_cap) {
        size_t cap = d->arena_cap ? d->arena_cap : ARENA_CHUNK;
        while (cap < d->arena_len + n) cap <<= 1;
        char *nn = (char *)realloc(d->arena, cap);
        if (!nn) { set_err(p, "out of memory"); return NULL; }
        d->arena = nn;
        d->arena_cap = cap;
    }
    void *r = d->arena + d->arena_len;
    d->arena_len += n;
    memset(r, 0, n);
    return r;
}

static void ws(P *p) {
    while (p->p < p->end) {
        char c = *p->p;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { p->p++; continue; }
        break;
    }
}

static int eat(P *p, char c) {
    if (p->p < p->end && *p->p == c) { p->p++; return 1; }
    return 0;
}

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Encodes one UTF-32 code point as UTF-8 into dst (up to 4 bytes); returns bytes written. */
static int put_utf8(char *dst, unsigned cp) {
    if (cp < 0x80) { dst[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        dst[0] = (char)(0xC0 | (cp >> 6));
        dst[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        dst[0] = (char)(0xE0 | (cp >> 12));
        dst[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        dst[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    dst[0] = (char)(0xF0 | (cp >> 18));
    dst[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    dst[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    dst[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

static char *parse_string(P *p) {
    if (!eat(p, '"')) { set_err(p, "expected '\"'"); return NULL; }
    /* worst case each source byte becomes one output byte; \uXXXX shrinks, so len is an upper bound */
    size_t max = (size_t)(p->end - p->p);
    char *out = (char *)arena_alloc(p, max + 1);
    if (!out) return NULL;
    size_t o = 0;
    while (p->p < p->end) {
        unsigned char c = (unsigned char)*p->p++;
        if (c == '"') { out[o] = 0; return out; }
        if (c == '\\') {
            if (p->p >= p->end) { set_err(p, "unterminated escape"); return NULL; }
            char e = *p->p++;
            switch (e) {
                case '"':  out[o++] = '"';  break;
                case '\\': out[o++] = '\\'; break;
                case '/':  out[o++] = '/';  break;
                case 'b':  out[o++] = '\b'; break;
                case 'f':  out[o++] = '\f'; break;
                case 'n':  out[o++] = '\n'; break;
                case 'r':  out[o++] = '\r'; break;
                case 't':  out[o++] = '\t'; break;
                case 'u': {
                    if (p->end - p->p < 4) { set_err(p, "short \\u escape"); return NULL; }
                    unsigned cp = 0;
                    for (int i = 0; i < 4; i++) {
                        int h = hexval(*p->p++);
                        if (h < 0) { set_err(p, "bad \\u digit"); return NULL; }
                        cp = (cp << 4) | (unsigned)h;
                    }
                    if (cp >= 0xD800 && cp <= 0xDBFF && p->end - p->p >= 6 &&
                        p->p[0] == '\\' && p->p[1] == 'u') {
                        const char *save = p->p;
                        p->p += 2;
                        unsigned lo = 0;
                        for (int i = 0; i < 4; i++) { lo = (lo << 4) | (unsigned)hexval(*p->p++); }
                        if (lo >= 0xDC00 && lo <= 0xDFFF)
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        else p->p = save;              /* lone high surrogate: keep as-is */
                    }
                    o += (size_t)put_utf8(out + o, cp);
                    break;
                }
                default: set_err(p, "unknown escape"); return NULL;
            }
            continue;
        }
        if (c < 0x20) { set_err(p, "raw control character in string"); return NULL; }
        out[o++] = (char)c;
    }
    set_err(p, "unterminated string");
    return NULL;
}

static wjson_value *parse_value(P *p);

static wjson_value *new_value(P *p, wjson_type t) {
    wjson_value *v = (wjson_value *)arena_alloc(p, sizeof(*v));
    if (v) v->type = t;
    return v;
}

static wjson_value *parse_array(P *p) {
    if (!eat(p, '[')) { set_err(p, "expected '['"); return NULL; }
    /* grow in arena: count first pass is not possible, so build a temp vector then copy */
    size_t cap = 8, n = 0;
    wjson_value *tmp = (wjson_value *)malloc(cap * sizeof(*tmp));
    if (!tmp) { set_err(p, "out of memory"); return NULL; }
    ws(p);
    if (eat(p, ']')) {
        wjson_value *v = new_value(p, WJSON_ARRAY);
        free(tmp);
        if (v) { v->items = NULL; v->count = 0; }
        return v;
    }
    for (;;) {
        wjson_value *item = parse_value(p);
        if (!item) { free(tmp); return NULL; }
        if (n == cap) {
            cap <<= 1;
            wjson_value *nn = (wjson_value *)realloc(tmp, cap * sizeof(*tmp));
            if (!nn) { free(tmp); set_err(p, "out of memory"); return NULL; }
            tmp = nn;
        }
        tmp[n++] = *item;
        ws(p);
        if (eat(p, ',')) { ws(p); continue; }
        if (eat(p, ']')) break;
        set_err(p, "expected ',' or ']'");
        free(tmp);
        return NULL;
    }
    wjson_value *v = new_value(p, WJSON_ARRAY);
    if (!v) { free(tmp); return NULL; }
    v->count = n;
    v->items = (wjson_value *)arena_alloc(p, n * sizeof(wjson_value));
    if (!v->items) { free(tmp); return NULL; }
    memcpy(v->items, tmp, n * sizeof(wjson_value));
    free(tmp);
    return v;
}

static wjson_value *parse_object(P *p) {
    if (!eat(p, '{')) { set_err(p, "expected '{'"); return NULL; }
    size_t cap = 8, n = 0;
    char **tmpk = (char **)malloc(cap * sizeof(char *));
    wjson_value *tmpv = (wjson_value *)malloc(cap * sizeof(wjson_value));
    if (!tmpk || !tmpv) { free(tmpk); free(tmpv); set_err(p, "out of memory"); return NULL; }
    ws(p);
    if (eat(p, '}')) {
        free(tmpk); free(tmpv);
        wjson_value *v = new_value(p, WJSON_OBJECT);
        return v;
    }
    for (;;) {
        ws(p);
        char *key = parse_string(p);
        if (!key) { free(tmpk); free(tmpv); return NULL; }
        ws(p);
        if (!eat(p, ':')) { set_err(p, "expected ':'"); free(tmpk); free(tmpv); return NULL; }
        ws(p);
        wjson_value *val = parse_value(p);
        if (!val) { free(tmpk); free(tmpv); return NULL; }
        if (n == cap) {
            cap <<= 1;
            char **nk = (char **)realloc(tmpk, cap * sizeof(char *));
            wjson_value *nv = (wjson_value *)realloc(tmpv, cap * sizeof(wjson_value));
            if (!nk || !nv) { free(nk ? nk : tmpk); free(nv ? nv : tmpv); set_err(p, "out of memory"); return NULL; }
            tmpk = nk; tmpv = nv;
        }
        tmpk[n] = key;
        tmpv[n] = *val;
        n++;
        ws(p);
        if (eat(p, ',')) continue;
        if (eat(p, '}')) break;
        set_err(p, "expected ',' or '}'");
        free(tmpk); free(tmpv);
        return NULL;
    }
    wjson_value *v = new_value(p, WJSON_OBJECT);
    if (!v) { free(tmpk); free(tmpv); return NULL; }
    v->count = n;
    v->keys = (char **)arena_alloc(p, n * sizeof(char *));
    v->values = (wjson_value *)arena_alloc(p, n * sizeof(wjson_value));
    if (!v->keys || !v->values) { free(tmpk); free(tmpv); return NULL; }
    memcpy(v->keys, tmpk, n * sizeof(char *));
    memcpy(v->values, tmpv, n * sizeof(wjson_value));
    free(tmpk); free(tmpv);
    return v;
}

static wjson_value *parse_number(P *p) {
    const char *s = p->p;
    if (p->p < p->end && (*p->p == '-' || *p->p == '+')) p->p++;
    int digits = 0;
    while (p->p < p->end && *p->p >= '0' && *p->p <= '9') { p->p++; digits++; }
    if (p->p < p->end && *p->p == '.') {
        p->p++;
        while (p->p < p->end && *p->p >= '0' && *p->p <= '9') { p->p++; digits++; }
    }
    if (digits == 0) { set_err(p, "bad number"); return NULL; }
    if (p->p < p->end && (*p->p == 'e' || *p->p == 'E')) {
        p->p++;
        if (p->p < p->end && (*p->p == '-' || *p->p == '+')) p->p++;
        int ed = 0;
        while (p->p < p->end && *p->p >= '0' && *p->p <= '9') { p->p++; ed++; }
        if (ed == 0) { set_err(p, "bad exponent"); return NULL; }
    }
    size_t n = (size_t)(p->p - s);
    char buf[64];
    if (n >= sizeof(buf)) { set_err(p, "number too long"); return NULL; }
    memcpy(buf, s, n);
    buf[n] = 0;
    wjson_value *v = new_value(p, WJSON_NUMBER);
    if (v) v->number = strtod(buf, NULL);
    return v;
}

static wjson_value *parse_value(P *p) {
    if (++p->depth > 200) { set_err(p, "nesting too deep"); return NULL; }
    ws(p);
    if (p->p >= p->end) { set_err(p, "unexpected end of input"); p->depth--; return NULL; }
    wjson_value *v = NULL;
    char c = *p->p;
    if (c == '{')      v = parse_object(p);
    else if (c == '[') v = parse_array(p);
    else if (c == '"') {
        char *s = parse_string(p);
        if (s) { v = new_value(p, WJSON_STRING); if (v) v->string = s; }
    } else if (c == 't' && p->end - p->p >= 4 && !strncmp(p->p, "true", 4)) {
        p->p += 4; v = new_value(p, WJSON_BOOL); if (v) v->boolean = 1;
    } else if (c == 'f' && p->end - p->p >= 5 && !strncmp(p->p, "false", 5)) {
        p->p += 5; v = new_value(p, WJSON_BOOL); if (v) v->boolean = 0;
    } else if (c == 'n' && p->end - p->p >= 4 && !strncmp(p->p, "null", 4)) {
        p->p += 4; v = new_value(p, WJSON_NULL);
    } else if (c == '-' || c == '+' || (c >= '0' && c <= '9')) {
        v = parse_number(p);
    } else {
        set_err(p, "unexpected character");
    }
    p->depth--;
    return v;
}

int wjson_parse(wjson_doc *doc, const char *text, size_t len) {
    if (!doc) return -1;
    memset(doc, 0, sizeof(*doc));
    if (!text) { snprintf(doc->error, sizeof(doc->error), "no input"); return -1; }
    P p;
    memset(&p, 0, sizeof(p));
    p.doc = doc;
    p.p = text;
    p.start = text;
    p.end = text + len;
    doc->root = parse_value(&p);
    if (!doc->root) {
        if (!doc->error[0]) snprintf(doc->error, sizeof(doc->error), "parse failed");
        return -1;
    }
    ws(&p);
    if (p.p != p.end) {                     /* trailing garbage is an error, not a warning */
        set_err(&p, "trailing characters after top-level value");
        return -1;
    }
    return 0;
}

int wjson_parse_file(wjson_doc *doc, const char *path) {
    if (!doc || !path) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) { memset(doc, 0, sizeof(*doc)); snprintf(doc->error, sizeof(doc->error), "cannot open %s", path); return -1; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long n = ftell(f);
    if (n < 0) { fclose(f); return -1; }
    rewind(f);
    char *buf = (char *)malloc((size_t)n + 1);
    if (!buf) { fclose(f); return -1; }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    buf[got] = 0;
    int rc = wjson_parse(doc, buf, got);
    free(buf);
    return rc;
}

void wjson_free(wjson_doc *doc) {
    if (!doc) return;
    free(doc->arena);
    memset(doc, 0, sizeof(*doc));
}

const wjson_value *wjson_get(const wjson_value *obj, const char *key) {
    if (!obj || obj->type != WJSON_OBJECT || !key) return NULL;
    for (size_t i = 0; i < obj->count; i++)
        if (obj->keys[i] && !strcmp(obj->keys[i], key)) return &obj->values[i];
    return NULL;
}

const wjson_value *wjson_at(const wjson_value *arr, size_t i) {
    if (!arr || arr->type != WJSON_ARRAY || i >= arr->count) return NULL;
    return &arr->items[i];
}

size_t wjson_count(const wjson_value *v) {
    if (!v) return 0;
    if (v->type == WJSON_ARRAY || v->type == WJSON_OBJECT) return v->count;
    return 0;
}

const char *wjson_string(const wjson_value *v, const char *fallback) {
    return (v && v->type == WJSON_STRING && v->string) ? v->string : fallback;
}

double wjson_number(const wjson_value *v, double fallback) {
    return (v && v->type == WJSON_NUMBER) ? v->number : fallback;
}

int wjson_bool(const wjson_value *v, int fallback) {
    return (v && v->type == WJSON_BOOL) ? v->boolean : fallback;
}
