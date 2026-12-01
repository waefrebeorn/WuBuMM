/* wubu_bpe_detok.h — ids back to text, the direction the encoder never needed until output streaming.
 *
 * Byte-level BPE stores tokens as *byte-level strings*: byte b is written as the code point given by bytes_to_unicode(),
 * which leaves printable ASCII and most of Latin-1 alone but pushes the awkward bytes (0x00-0x20, 0x7f-0xa0) into
 * U+0100..U+0143. Decoding therefore has to undo that mapping, and the result is a byte stream that may not be valid
 * UTF-8: a token boundary can land mid-sequence, and a model can emit any byte at all. HuggingFace resolves this with
 * bytes.decode("utf-8", errors="replace"), so parity means reproducing CPython's replacement behaviour exactly rather
 * than producing "reasonable" output.
 *
 * Two rules this file exists to keep:
 *   1. The inverse map is derived from the same construction the encoder uses, not hardcoded, so both directions stay in
 *      step if the construction is ever revisited.
 *   2. A token that is not byte-level encoded -- an added/special token, which the loader matches on raw text -- is copied
 *      through literally. Running it through the inverse map would corrupt every "<|im_start|>"-style marker.
 *
 * C11, header-only, no allocation beyond the caller's tables.
 */
#ifndef WUBU_BPE_DETOK_H
#define WUBU_BPE_DETOK_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>

#include "wubu_tok_json.h"
#include "wubu_bytelevel.h"

/* Header-only helpers: a translation unit that needs only the sanitiser must not warn about the rest. */
#ifndef WUBU_DETOK_UNUSED
#if defined(__GNUC__)
#define WUBU_DETOK_UNUSED __attribute__((unused))
#else
#define WUBU_DETOK_UNUSED
#endif
#endif

/* One decoded id. raw = 1 means the string is literal text (added/special token), not bytelevel-encoded. */
typedef struct {
    const char *s;
    uint32_t len;
    uint8_t raw;     /* literal text, not bytelevel-encoded */
    uint8_t special; /* from added_tokens[].special -- only these are dropped by skip_special */
    uint8_t present;
} wubu_detok_entry;

/* Decodes UTF-8 enough to walk a token string; returns the number of code points, or (size_t)-1 when malformed. */
static WUBU_DETOK_UNUSED size_t wubu_detok_cps(const char *s, uint32_t n, uint32_t *out, size_t cap) {
    size_t k = 0, i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        uint32_t cp;
        size_t need;
        if (c < 0x80) { cp = c; need = 0; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1Fu; need = 1; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0Fu; need = 2; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07u; need = 3; }
        else return (size_t)-1;
        if (i + need >= n) return (size_t)-1; /* needs continuation bytes that are not there */
        for (size_t j = 1; j <= need; j++) {
            unsigned char cc = (unsigned char)s[i + j];
            if ((cc & 0xC0) != 0x80) return (size_t)-1;
            cp = (cp << 6) | (cc & 0x3Fu);
        }
        if (k >= cap) return (size_t)-1;
        out[k++] = cp;
        i += need + 1;
    }
    return k;
}

/* Appends the UTF-8 encoding of cp. Returns bytes written (1..4), or 0 when cp is not a legal code point. */
static WUBU_DETOK_UNUSED size_t wubu_detok_put_utf8(char *dst, uint32_t cp) {
    if (cp < 0x80) { dst[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        dst[0] = (char)(0xC0 | (cp >> 6));
        dst[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        if (cp >= 0xD800 && cp <= 0xDFFF) return 0; /* lone surrogate: not encodable */
        dst[0] = (char)(0xE0 | (cp >> 12));
        dst[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        dst[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    if (cp <= 0x10FFFF) {
        dst[0] = (char)(0xF0 | (cp >> 18));
        dst[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        dst[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        dst[3] = (char)(0x80 | (cp & 0x3F));
        return 4;
    }
    return 0;
}

/* Replaces malformed UTF-8 with U+FFFD the way CPython's errors="replace" does: one replacement per maximal subpart.
 * A truncated sequence at end of input consumes the whole prefix; a bad continuation consumes only the prefix before it. */
static size_t wubu_detok_sanitize(const unsigned char *in, size_t n, char *out) {
    size_t i = 0, o = 0;
    while (i < n) {
        unsigned char c = in[i];
        size_t need;
        unsigned char lo = 0x80, hi = 0xBF;
        if (c < 0x80) { out[o++] = (char)c; i++; continue; }
        else if ((c & 0xE0) == 0xC0) { need = 1; if (c < 0xC2) goto bad; }          /* overlong */
        else if ((c & 0xF0) == 0xE0) { need = 2; if (c == 0xE0) lo = 0xA0; if (c == 0xED) hi = 0x9F; }
        else if ((c & 0xF8) == 0xF0) { need = 3; if (c == 0xF0) lo = 0x90; if (c == 0xF4) hi = 0x8F;
            /* 0xF5..0xF7 lead code points above U+10FFFF: fuzzing against CPython caught these being accepted. */
            if (c > 0xF4) goto bad; }
        else if ((c & 0xFC) == 0xF8 || (c & 0xFE) == 0xFC) goto bad;               /* 5/6-byte: never legal */
        else goto bad;
        {
            size_t j = 1;
            while (j <= need) {
                if (i + j >= n) { /* truncated at end: CPython emits one replacement for the prefix */
                    out[o++] = (char)0xEF; out[o++] = (char)0xBF; out[o++] = (char)0xBD;
                    return o;
                }
                unsigned char cc = in[i + j];
                unsigned char l = (j == 1) ? lo : 0x80, h = (j == 1) ? hi : 0xBF;
                if (cc < l || cc > h) {
                    out[o++] = (char)0xEF; out[o++] = (char)0xBF; out[o++] = (char)0xBD;
                    i += j; /* consume the valid prefix, resume at the offending byte */
                    goto next;
                }
                j++;
            }
            memcpy(out + o, in + i, need + 1);
            o += need + 1;
            i += need + 1;
            continue;
        }
    bad:
        out[o++] = (char)0xEF; out[o++] = (char)0xBF; out[o++] = (char)0xBD;
        i++;
    next:;
    }
    return o;
}


/* ---------------------------------------------------------------------------------------------------------------
 * Turning the loader's tables into id -> entry, then entries back into text.
 * ------------------------------------------------------------------------------------------------------------ */

/* The vocabulary is stored token->id for encoding; decoding needs the inverse, built once. `added` tokens are matched on
 * raw text by the encoder and must be copied literally here -- running a marker like <|im_start|> through the bytelevel
 * inverse map would mangle it into nonsense. Returns 0 on success, -1 on allocation failure. */
static WUBU_DETOK_UNUSED
int wubu_detok_index(const wubu_tok_tables *t, wubu_detok_entry **out, uint32_t *out_n) {
    uint32_t max_id = 0;
    for (uint32_t i = 0; i <= t->vocab.mask; i++) {
        const wubu_tok_kv *kv = &t->vocab.slots[i];
        if (kv->key && kv->val >= 0 && (uint32_t)kv->val > max_id) max_id = (uint32_t)kv->val;
    }
    for (uint32_t i = 0; i < t->n_added; i++)
        if (t->added[i].id >= 0 && (uint32_t)t->added[i].id > max_id) max_id = (uint32_t)t->added[i].id;
    wubu_detok_entry *tab = (wubu_detok_entry *)calloc((size_t)max_id + 1u, sizeof *tab);
    if (!tab) return -1;
    for (uint32_t i = 0; i <= t->vocab.mask; i++) {
        const wubu_tok_kv *kv = &t->vocab.slots[i];
        if (!kv->key || kv->val < 0) continue;
        tab[kv->val].s = kv->key;
        tab[kv->val].len = kv->klen;
        tab[kv->val].raw = 0;
        tab[kv->val].present = 1;
    }
    for (uint32_t i = 0; i < t->n_added; i++) {
        int32_t id = t->added[i].id;
        if (id < 0) continue;
        tab[id].s = t->added[i].s;
        tab[id].len = t->added[i].len;
        tab[id].raw = 1;
        tab[id].special = t->added[i].special;
        tab[id].present = 1;
    }
    *out = tab;
    *out_n = max_id + 1u;
    return 0;
}

/* Bytes a decode of `ids` will produce at most, so the caller can size one buffer instead of growing. */
static WUBU_DETOK_UNUSED
size_t wubu_detok_bytes_needed(const wubu_detok_entry *tab, uint32_t n_tab, const int32_t *ids, size_t n_ids) {
    size_t total = 0;
    for (size_t i = 0; i < n_ids; i++) {
        int32_t id = ids[i];
        if (id < 0 || (uint32_t)id >= n_tab || !tab[id].present) continue;
        total += tab[id].len + 1u; /* +1: a non-bytelevel code point may expand to up to 4 bytes; len+1 covers ASCII */
    }
    /* The sanitiser's worst case is 3 bytes (U+FFFD) per input byte. Sizing for 2x happened to be enough -- a byte above
     * 0x7f is a 2-byte token string, so decoded bytes are at most half the table bytes -- but that is luck, not proof.
     * 3x is provably sufficient and costs one allocation we already make once. */
    return total * 3u + 16u;
}

/* Decodes ids to UTF-8 text. `skip_special` drops ids that came from added_tokens, matching HF's default. Returns the
 * number of bytes written, or (size_t)-1 for an id with no entry. `out` must hold wubu_detok_bytes_needed() bytes. */
static WUBU_DETOK_UNUSED
size_t wubu_bpe_detok_bytes(const wubu_detok_entry *tab, uint32_t n_tab, const int32_t *ids, size_t n_ids,
                            int skip_special, unsigned char *out, size_t cap) {
    size_t b = 0;
    uint32_t *cps = (uint32_t *)malloc(4096u * sizeof *cps);
    if (!cps) return (size_t)-1;
    for (size_t i = 0; i < n_ids; i++) {
        int32_t id = ids[i];
        if (id < 0 || (uint32_t)id >= n_tab || !tab[id].present) { free(cps); return (size_t)-1; }
        const wubu_detok_entry *e = &tab[id];
        if (e->raw) {
            if (skip_special && e->special) continue;
            if (b + e->len > cap) { free(cps); return (size_t)-1; }
            memcpy(out + b, e->s, e->len);
            b += e->len;
            continue;
        }
        size_t ncp = wubu_detok_cps(e->s, e->len, cps, 4096u);
        if (ncp == (size_t)-1) { free(cps); return (size_t)-1; }
        for (size_t k = 0; k < ncp; k++) {
            uint32_t cp = cps[k];
            int byte = wubu_bytelevel_cp_to_byte(cp);
            if (byte >= 0) {
                if (b + 1u > cap) { free(cps); return (size_t)-1; }
                out[b++] = (unsigned char)byte;
            } else {
                /* Not a bytelevel code point. Real bytelevel vocabularies never contain one; encode it literally rather
                 * than inventing bytes, so an unusual model decodes to what it says instead of to garbage. */
                char tmp[4];
                size_t w = wubu_detok_put_utf8(tmp, cp);
                if (w == 0 || b + w > cap) { free(cps); return (size_t)-1; }
                memcpy(out + b, tmp, w);
                b += w;
            }
        }
    }
    free(cps);
    return b;
}

/* Bytes first, sanitiser second, so a streaming caller can hold back a half-finished character before it is committed. */
static WUBU_DETOK_UNUSED
size_t wubu_bpe_detok(const wubu_detok_entry *tab, uint32_t n_tab, const int32_t *ids, size_t n_ids,
                      int skip_special, char *out) {
    size_t need = wubu_detok_bytes_needed(tab, n_tab, ids, n_ids);
    unsigned char *bytes = (unsigned char *)malloc(need);
    if (!bytes) return (size_t)-1;
    size_t b = wubu_bpe_detok_bytes(tab, n_tab, ids, n_ids, skip_special, bytes, need);
    if (b == (size_t)-1) { free(bytes); return (size_t)-1; }
    size_t n = wubu_detok_sanitize(bytes, b, out);
    free(bytes);
    return n;
}

/* Bytes a single id can expand to, worst case: a raw token plus a literal multi-byte code point. */
static WUBU_DETOK_UNUSED
size_t wubu_detok_id_max_bytes(const wubu_detok_entry *tab, uint32_t n_tab, int32_t id) {
    if (id < 0 || (uint32_t)id >= n_tab || !tab[id].present) return 0;
    return (size_t)tab[id].len * 4u + 8u;
}

/* How many bytes can be decoded right now, when more ids may still arrive.
 *
 * A trailing *incomplete* sequence is held back: a character split across two tokens must be emitted once, whole, not as
 * U+FFFD followed by a second U+FFFD. Bytes that are invalid rather than incomplete are never held -- they can never
 * become valid, so they are emitted (as U+FFFD) immediately. This is the property HF's DecodeStream and vLLM's detokeniser
 * aim at; holding on the exact byte prefix rather than sniffing for a trailing replacement character keeps it unambiguous
 * for a stream that genuinely contains U+FFFD. */
static WUBU_DETOK_UNUSED
size_t wubu_utf8_stable_len(const unsigned char *s, size_t n) {
    size_t back_max = n < 4u ? n : 4u;
    for (size_t back = 1; back <= back_max; back++) {
        size_t pos = n - back;
        unsigned char c = s[pos];
        size_t L;
        if (c < 0x80) L = 1;
        else if ((c & 0xE0) == 0xC0) L = 2;
        else if ((c & 0xF0) == 0xE0) L = 3;
        else if ((c & 0xF8) == 0xF0) L = 4;
        else continue; /* continuation or impossible lead: not a sequence start, keep walking back */
        if (L == 1 || n - pos >= L) return n; /* a complete unit, so everything is stable */
        /* Incomplete: hold it back only if the bytes present could still become valid. */
        int viable = 1;
        for (size_t k = 1; pos + k < n && viable; k++) {
            unsigned char cc = s[pos + k];
            if ((cc & 0xC0) != 0x80) { viable = 0; break; }
            if (k == 1) {
                if (c < 0xC2 || c > 0xF4) viable = 0;                 /* overlong or above U+10FFFF */
                else if (c == 0xE0 && cc < 0xA0) viable = 0;
                else if (c == 0xED && cc > 0x9F) viable = 0;           /* surrogates */
                else if (c == 0xF0 && cc < 0x90) viable = 0;
                else if (c == 0xF4 && cc > 0x8F) viable = 0;
            }
        }
        if (viable) return pos;
    }
    return n; /* four trailing bytes with no sequence start: nothing could complete it */
}

/* Whitespace-separated ids, accumulated digit by digit. Never strtol: a frame buffer is exactly as long as its length
 * line said with no NUL after it, so strtol on the last id walks into whatever the previous, longer frame left behind and
 * returns a different number -- which then decodes as an id that is not in the vocabulary. */
static WUBU_DETOK_UNUSED
int wubu_detok_parse_ids(const char *ts, size_t tn, int32_t **out, size_t *n_out, const char **err) {
    int32_t *ids = (int32_t *)malloc((tn + 1u) * sizeof *ids);
    if (!ids) { *err = "out-of-memory"; return -1; }
    size_t n = 0;
    for (const char *q = ts; q < ts + tn;) {
        while (q < ts + tn && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
        if (q >= ts + tn) break;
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

/* Held-back ids for streaming decode. Kept in the caller so an unrelated request between two id frames (an encode, say)
 * cannot throw away a half-finished character.
 *
 * Ids, not bytes, because that is what the reference does and it is observable: a token can carry a space *and* the start
 * of a character (Qwen's "ĠðŁ" is 0x20 0xF0 0x9F). Holding only the truncated bytes would emit that space one step early;
 * holding the whole token until its text is complete emits it together with the character, which is what HF DecodeStream
 * does. Re-decoding a handful of pending ids costs nothing and keeps the rule one line long. */
typedef struct {
    int32_t *pend;
    size_t n, cap;
} wubu_detok_stream;

/* Decodes one frame of ids to text. Returns the byte count and stores a malloc'd string in *out (caller frees), or -1 with
 * *err naming the reason. With a stream state the trailing incomplete UTF-8 sequence is carried over to the next frame. */
static WUBU_DETOK_UNUSED
long wubu_detok_frame(const wubu_detok_entry *tab, uint32_t n_tab, const char *payload, size_t pn, int skip_special,
                      wubu_detok_stream *st, char **out, const char **err) {
    int32_t *ids = NULL;
    size_t n_ids = 0;
    *out = NULL;

    /* "R" on a streaming connection means: a new generation starts, forget any held-back ids. Without it a client that
     * reuses one process for several generations inherits the previous one's half-character, and the first character of
     * the new text can be emitted together with the tail of the old one. Found by fuzzing: the harness compared 400
     * unrelated id lists through one connection against a fresh HF DecodeStream per list, and the leftovers showed up as
     * a Devanagari matra and a replacement char in front of text that had nothing to do with them. */
    if (pn == 1 && payload[0] == 'R') {
        if (st) st->n = 0;
        char *empty = (char *)malloc(1);
        if (!empty) { *err = "out-of-memory"; return -1; }
        empty[0] = '\0';
        *out = empty;
        return 0;
    }

    if (wubu_detok_parse_ids(payload, pn, &ids, &n_ids, err) != 0) return -1;
    if (!ids) { *err = "out-of-memory"; return -1; }

    /* Streaming: the pending ids are the state, and the text is re-derived from all of them on every step. A static dummy
     * stands in for "no ids" so a zero-length call never passes NULL through pointer arithmetic. */
    static const int32_t no_ids = 0;
    if (st) {
        if (st->n + n_ids > st->cap) {
            size_t want = st->n + n_ids + 16u;
            int32_t *np = (int32_t *)realloc(st->pend, want * sizeof *np);
            if (!np) { free(ids); *err = "out-of-memory"; return -1; }
            st->pend = np;
            st->cap = want;
        }
        if (n_ids) memcpy(st->pend + st->n, ids, n_ids * sizeof *ids);
        st->n += n_ids;
        free(ids);
    }

    /* The buffer size and the byte extraction are done per branch rather than through a shared pointer: keeping one
     * `use_ids` across the branch made -O2's clone report a false "may be used uninitialized" that hid real warnings. */
    size_t per = 8, nb = 0;
    if (st) {
        const int32_t *pend = st->pend ? st->pend : &no_ids;
        for (size_t i = 0; i < st->n; i++) per += wubu_detok_id_max_bytes(tab, n_tab, pend[i]);
        unsigned char *fb = (unsigned char *)malloc(per);
        if (!fb) { *err = "out-of-memory"; return -1; }
        nb = wubu_bpe_detok_bytes(tab, n_tab, pend, st->n, skip_special, fb, per);
        if (nb == (size_t)-1) { free(fb); *err = "id-not-in-vocabulary"; return -1; }
        char *text = (char *)malloc(nb * 4u + 8u);
        if (!text) { free(fb); *err = "out-of-memory"; return -1; }
        size_t tn = wubu_detok_sanitize(fb, nb, text);
        free(fb);
        /* Reference rule, and it is exactly this simple: a chunk is ready only when its text does not end in U+FFFD. If it
         * does, nothing is emitted and every pending id is kept -- including ids whose own text was already complete --
         * which is why a space sharing a token with the start of a character arrives together with the character instead
         * of before it. Verified per step against HF DecodeStream (tools/tok_stream_parity.py), not against the final
         * string, because both timings concatenate to the same text. */
        if (tn >= 3u && (unsigned char)text[tn - 3u] == 0xEF && (unsigned char)text[tn - 2u] == 0xBF &&
            (unsigned char)text[tn - 1u] == 0xBD) {
            free(text);
            char *empty = (char *)malloc(1);
            if (!empty) { *err = "out-of-memory"; return -1; }
            empty[0] = '\0';
            *out = empty;
            return 0;
        }
        st->n = 0;
        *out = text;
        return (long)tn;
    }

    for (size_t i = 0; i < n_ids; i++) per += wubu_detok_id_max_bytes(tab, n_tab, ids[i]);
    unsigned char *fb = (unsigned char *)malloc(per);
    if (!fb) { free(ids); *err = "out-of-memory"; return -1; }
    nb = wubu_bpe_detok_bytes(tab, n_tab, ids, n_ids, skip_special, fb, per);
    free(ids);
    if (nb == (size_t)-1) { free(fb); *err = "id-not-in-vocabulary"; return -1; }
    char *text = (char *)malloc(nb * 4u + 8u);
    if (!text) { free(fb); *err = "out-of-memory"; return -1; }
    size_t tn = wubu_detok_sanitize(fb, nb, text);
    free(fb);
    *out = text;
    return (long)tn;
}

#endif /* WUBU_BPE_DETOK_H */
