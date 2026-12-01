/* wubu_bpe.h — the Qwen/CL100K pre-tokenizer split and byte-pair merge, in C11.
 *
 * Reproduces, exactly:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 * then GPT-2 byte-level mapping, then greedy lowest-rank merging. Alternation is leftmost-first and quantifiers are
 * greedy with backtracking, which matters for two cases in particular:
 *   - `\s+(?!\S)` gives back one space when the run is followed by a non-space, so "   x" splits as "  " then " " then "x"
 *   - `\s*[\r\n]+` ends at the last CR/LF of a whitespace run, so "  \n\n  " splits as "  \n\n" then "  "
 *
 * Requires src/wubu_unicode_tables.h (generated) and src/wubu_bytelevel.h.
 */
#ifndef WUBU_BPE_H
#define WUBU_BPE_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "wubu_unicode_tables.h"
#include "wubu_bytelevel.h"
#include "wubu_nfc.h"
#include "wubu_tok_json.h"

/* Unicode White_Space, which is what the regex crate's \s means. */
static int wubu_bpe_is_space(uint32_t c) {
    if (c == 0x09u || c == 0x0Au || c == 0x0Bu || c == 0x0Cu || c == 0x0Du || c == 0x20u) return 1;
    if (c == 0x85u || c == 0xA0u || c == 0x1680u || c == 0x2028u || c == 0x2029u || c == 0x202Fu ||
        c == 0x205Fu || c == 0x3000u) return 1;
    if (c >= 0x2000u && c <= 0x200Au) return 1;
    return 0;
}

static int wubu_bpe_is_crlf(uint32_t c) { return c == 0x0Au || c == 0x0Du; }

static uint32_t wubu_bpe_lower(uint32_t c) {
    if (c >= 'A' && c <= 'Z') return c + 32u;
    /* ASCII-only case folding: the clitic alternative is `(?i:'s|...)` over English, and no other case participates. */
    return c;
}

/* Decodes UTF-8 into code points and byte offsets. Returns count, or -1 on malformed input. */
static long wubu_bpe_decode(const char *s, size_t n, uint32_t *cps, size_t *offs) {
    size_t i = 0, k = 0;
    while (i < n) {
        unsigned char b = (unsigned char)s[i];
        uint32_t cp;
        size_t len;
        if (b < 0x80u) { cp = b; len = 1; }
        else if ((b & 0xE0u) == 0xC0u) { cp = b & 0x1Fu; len = 2; }
        else if ((b & 0xF0u) == 0xE0u) { cp = b & 0x0Fu; len = 3; }
        else if ((b & 0xF8u) == 0xF0u) { cp = b & 0x07u; len = 4; }
        else return -1;
        if (i + len > n) return -1;
        for (size_t j = 1; j < len; j++) {
            unsigned char c = (unsigned char)s[i + j];
            if ((c & 0xC0u) != 0x80u) return -1;
            cp = (cp << 6) | (c & 0x3Fu);
        }
        cps[k] = cp;
        offs[k] = i;
        k++;
        i += len;
    }
    offs[k] = n;
    return (long)k;
}

/* GPT-2's pre-tokenizer rule, for byte-level vocabularies that hand splitting to ByteLevel instead of declaring a Split:
 *
 *   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
 *
 * What differs from Qwen's rule, and would silently produce wrong ids if reused: no (?i) (so "I'M" is not a contraction),
 * digits group as a run rather than one at a time, there is no CR/LF-specific alternative, and the optional single space
 * applies to letter/number/punctuation runs alike. */
static size_t wubu_bpe_match_len_gpt2(const uint32_t *cp, size_t n, size_t i) {
    /* 1: contractions, case-sensitive as written */
    if (cp[i] == '\'' && i + 1 < n) {
        uint32_t a = cp[i + 1];
        if (a == 'r' || a == 'v') {
            if (i + 2 < n && cp[i + 2] == 'e') return 3;
        } else if (a == 'l') {
            if (i + 2 < n && cp[i + 2] == 'l') return 3;
        } else if (a == 's' || a == 't' || a == 'm' || a == 'd') {
            return 2;
        }
    }

    /* The optional space belongs to alternatives 2-4 only when something they can match follows it. */
    size_t j = i;
    if (cp[i] == ' ' && i + 1 < n) {
        uint32_t b = cp[i + 1];
        if (wubu_uni_is_letter(b) || wubu_uni_is_number(b) ||
            (!wubu_bpe_is_space(b) && !wubu_uni_is_letter(b) && !wubu_uni_is_number(b)))
            j = i + 1;
    }
    if (wubu_uni_is_letter(cp[j])) {
        size_t k = j;
        while (k < n && wubu_uni_is_letter(cp[k])) k++;
        return k - i;
    }
    if (wubu_uni_is_number(cp[j])) {
        size_t k = j;
        while (k < n && wubu_uni_is_number(cp[k])) k++;
        return k - i;
    }
    if (!wubu_bpe_is_space(cp[j]) && !wubu_uni_is_letter(cp[j]) && !wubu_uni_is_number(cp[j])) {
        size_t k = j;
        while (k < n && !wubu_bpe_is_space(cp[k]) && !wubu_uni_is_letter(cp[k]) && !wubu_uni_is_number(cp[k])) k++;
        return k - i;
    }

    /* 5 and 6: a whitespace run, giving back its last character when a non-space follows (\s+(?!\S) then \s+). A single
     * space before a non-space matches one character through the second alternative. */
    if (wubu_bpe_is_space(cp[i])) {
        size_t k = i;
        while (k < n && wubu_bpe_is_space(cp[k])) k++;
        if (k < n) return (k - i > 1) ? (k - 1 - i) : 1;
        return k - i;
    }
    return 0;
}

/* Length in code points of the pre-tokenizer match at i, or 0 if nothing matches (which the regex guarantees not to
 * happen: alternative 7 `\s+` plus alternative 2/3/4 cover every code point). */
static size_t wubu_bpe_match_len(const uint32_t *cp, size_t n, size_t i) {
    /* 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (cp[i] == '\'' && i + 1 < n) {
        uint32_t a = wubu_bpe_lower(cp[i + 1]);
        /* 'r/'v and 'l are different contractions with different third characters. Folding 'l into the 'r/'v test made
         * "'le..." match as the three-code-point contraction "'re", which cut the segment short: "'lef" became "'le"+"f"
         * and the le|f merge (rank 58982) never ran, giving [6,273,69] where the reference gives [6,59238]. */
        if (a == 'r' || a == 'v') {
            if (i + 2 < n && wubu_bpe_lower(cp[i + 2]) == 'e') return 3;      /* 're 've */
        } else if (a == 'l') {
            if (i + 2 < n && wubu_bpe_lower(cp[i + 2]) == 'l') return 3;      /* 'll */
        } else if (a == 's' || a == 't' || a == 'm' || a == 'd') {
            return 2;
        }
    }

    /* 2: [^\r\n\p{L}\p{N}]?\p{L}+ */
    {
        int cur_letter = wubu_uni_is_letter(cp[i]);
        if (cur_letter) {
            size_t j = i;
            while (j < n && wubu_uni_is_letter(cp[j])) j++;
            return j - i;
        }
        if (i + 1 < n && wubu_uni_is_letter(cp[i + 1]) &&
            !wubu_bpe_is_crlf(cp[i]) && !wubu_uni_is_letter(cp[i]) && !wubu_uni_is_number(cp[i])) {
            size_t j = i + 1;
            while (j < n && wubu_uni_is_letter(cp[j])) j++;
            return j - i;
        }
    }

    /* 3: \p{N} (one code point at a time) */
    if (wubu_uni_is_number(cp[i])) return 1;

    /* 4:  ?[^\s\p{L}\p{N}]+[\r\n]* */
    {
        size_t j = i;
        int had_space = 0;
        if (cp[i] == ' ' && i + 1 < n && !wubu_bpe_is_space(cp[i + 1]) && !wubu_uni_is_letter(cp[i + 1]) &&
            !wubu_uni_is_number(cp[i + 1])) {
            had_space = 1;
            j = i + 1;
        }
        if (!wubu_bpe_is_space(cp[j]) && !wubu_uni_is_letter(cp[j]) && !wubu_uni_is_number(cp[j])) {
            size_t k = j;
            while (k < n && !wubu_bpe_is_space(cp[k]) && !wubu_uni_is_letter(cp[k]) && !wubu_uni_is_number(cp[k])) k++;
            if (k > j) {
                while (k < n && wubu_bpe_is_crlf(cp[k])) k++;
                (void)had_space;
                return k - i;
            }
        }
        if (had_space) { /* the optional space alone cannot match: fall through to whitespace alternatives */ }
    }

    /* 5: \s*[\r\n]+ -> through the last CR/LF of the whitespace run */
    if (wubu_bpe_is_space(cp[i])) {
        size_t j = i;
        while (j < n && wubu_bpe_is_space(cp[j])) j++;
        size_t last_crlf = (size_t)-1;
        for (size_t k = i; k < j; k++)
            if (wubu_bpe_is_crlf(cp[k])) last_crlf = k;
        if (last_crlf != (size_t)-1) return (last_crlf + 1) - i;

        /* 6: \s+(?!\S) — succeeds outright at end of input; otherwise gives back one space */
        if (j == n) return j - i;
        if (j >= i + 2) return (j - 1) - i;

        /* 7: \s+ */
        return j - i;
    }

    /* Not reachable for well-formed text: [^\s\p{L}\p{N}]+ covers punctuation, \p{N} digits, letters, \s whitespace. */
    return 1;
}

/* Appends one byte-level symbol (UTF-8 encoding of a byte's alphabet code point). Returns bytes written. */
static size_t wubu_bpe_put_cp(char *dst, uint32_t cp) {
    if (cp < 0x80u) { dst[0] = (char)cp; return 1; }
    if (cp < 0x800u) { dst[0] = (char)(0xC0 | (cp >> 6)); dst[1] = (char)(0x80 | (cp & 0x3Fu)); return 2; }
    if (cp < 0x10000u) { dst[0] = (char)(0xE0 | (cp >> 12)); dst[1] = (char)(0x80 | ((cp >> 6) & 0x3Fu)); dst[2] = (char)(0x80 | (cp & 0x3Fu)); return 3; }
    dst[0] = (char)(0xF0 | (cp >> 18)); dst[1] = (char)(0x80 | ((cp >> 12) & 0x3Fu));
    dst[2] = (char)(0x80 | ((cp >> 6) & 0x3Fu)); dst[3] = (char)(0x80 | (cp & 0x3Fu)); return 4;
}

typedef struct { char *s; uint32_t len; } wubu_bpe_sym;

/* Merge keys are "left right" over two byte-level symbols, so their length is whatever the model's vocabulary says: 257
 * bytes on Qwen3-VL, but nothing in the format promises that. A fixed buffer silently DROPS every merge whose key does not
 * fit, and a dropped merge is a wrong id list with no error anywhere. Start on the stack and grow on demand instead. */
typedef struct { char stack[256]; char *p; size_t cap; } wubu_bpe_keybuf;

static void wubu_bpe_keybuf_init(wubu_bpe_keybuf *k) { k->p = k->stack; k->cap = sizeof k->stack; }
static void wubu_bpe_keybuf_free(wubu_bpe_keybuf *k) { if (k->p != k->stack) free(k->p); }

/* Returns a buffer holding "a b", or NULL when even that cannot be allocated. */
static char *wubu_bpe_keybuf_need(wubu_bpe_keybuf *k, size_t need) {
    if (need + 1u <= k->cap) return k->p;
    size_t ncap = need + 1u;
    char *nb = (char *)realloc(k->p == k->stack ? NULL : k->p, ncap);
    if (!nb) return NULL;
    k->p = nb;
    k->cap = ncap;
    return nb;
}

/* Symbol storage for one pre-tokenised segment. The original version malloc'd a string per input byte and again per
 * merge -- 1,800 allocations for a 1.8 KB prompt -- and allocator traffic dominated the encode cost (0.33 us/byte, ~23x
 * the cost of decoding the same ids). Merged strings never outlive the segment, so they all come from a bump arena
 * released once; a new block is added only when the current one is exhausted, so a normal segment touches one or two. */
typedef struct wubu_bpe_block {
    struct wubu_bpe_block *next;
    size_t cap;
    char data[];
} wubu_bpe_block;

typedef struct {
    char *p;
    size_t left;
    wubu_bpe_block *head;
} wubu_bpe_slab;

static void wubu_bpe_slab_init(wubu_bpe_slab *sl) {
    sl->p = NULL;
    sl->left = 0;
    sl->head = NULL;
}

static char *wubu_bpe_slab_alloc(wubu_bpe_slab *sl, size_t n) {
    if (n > sl->left) {
        size_t cap = n + 4096u;
        wubu_bpe_block *b = (wubu_bpe_block *)malloc(sizeof *b + cap);
        if (!b) return NULL;
        b->next = sl->head;
        b->cap = cap;
        sl->head = b;
        sl->p = b->data;
        sl->left = cap;
    }
    char *r = sl->p;
    sl->p += n;
    sl->left -= n;
    return r;
}

static void wubu_bpe_slab_free(wubu_bpe_slab *sl) {
    while (sl->head) {
        wubu_bpe_block *next = sl->head->next;
        free(sl->head);
        sl->head = next;
    }
    sl->p = NULL;
    sl->left = 0;
}

static void wubu_bpe_merge_word(wubu_bpe_sym *sym, uint32_t *nsym, const wubu_tok_map *merges, wubu_bpe_slab *sl) {
    wubu_bpe_keybuf kb;
    wubu_bpe_keybuf_init(&kb);
        while (*nsym > 1) {
        int32_t best = INT32_MAX;
        for (uint32_t i = 0; i + 1 < *nsym; i++) {
            uint32_t need = sym[i].len + 1u + sym[i + 1].len;
            char *key = wubu_bpe_keybuf_need(&kb, need);
            if (!key) break;
            memcpy(key, sym[i].s, sym[i].len);
            key[sym[i].len] = ' ';
            memcpy(key + sym[i].len + 1u, sym[i + 1].s, sym[i + 1].len);
            int32_t rank = 0;
            int hit = wubu_tok_map_get(merges, key, need, &rank) == 0;
            if (hit && rank < best) best = rank;
        }
        if (best == INT32_MAX) break;

        uint32_t out = 0;
        for (uint32_t i = 0; i < *nsym;) {
            if (i + 1 < *nsym) {
                uint32_t need = sym[i].len + 1u + sym[i + 1].len;
                char *key = wubu_bpe_keybuf_need(&kb, need);
                if (!key) { wubu_bpe_keybuf_free(&kb); return; }
                memcpy(key, sym[i].s, sym[i].len);
                key[sym[i].len] = ' ';
                memcpy(key + sym[i].len + 1u, sym[i + 1].s, sym[i + 1].len);
                int32_t rank = 0;
                if (wubu_tok_map_get(merges, key, need, &rank) == 0 && rank == best) {
                    uint32_t nl = sym[i].len + sym[i + 1].len;
                    char *joined = wubu_bpe_slab_alloc(sl, nl + 1u);
                    if (!joined) { wubu_bpe_keybuf_free(&kb); return; }
                    memcpy(joined, sym[i].s, sym[i].len);
                    memcpy(joined + sym[i].len, sym[i + 1].s, sym[i + 1].len);
                    joined[nl] = 0;
                    /* No free here: every symbol string in this segment lives in the slab and is released once at the
                     * end, which is what removed the allocator traffic from the hot loop. */
                    sym[out].s = joined;
                    sym[out].len = nl;
                    out++;
                    i += 2;
                    continue;
                }
            }
            sym[out++] = sym[i++];
        }
        *nsym = out;
    }
    wubu_bpe_keybuf_free(&kb);
}

/* Error codes for wubu_bpe_encode / _segment. */
#define WUBU_BPE_ERR_LOOKUP (-1)   /* a symbol has no id in the vocab: a real tokenizer bug */
#define WUBU_BPE_ERR_CAP    (-2)   /* ids buffer too small: the caller under-sized it */
#define WUBU_BPE_ERR_PATTERN (-3)  /* the file uses a normalizer/pre-tokenizer this encoder does not implement */

/* Worst-case id count for n input bytes. Derived, not guessed: one input code point can decompose into at most
 * WUBU_NFC_MAX_DECOMP code points (4, per the generated table), and each of those is at most 4 byte-level symbols.
 * Callers MUST size their buffer with this. Sizing it as (n_bytes + 1) is what made "a<Tibetan U+0F9D>b" -- 5 bytes,
 * 7 ids -- come back as -1 and look like an unencodable character instead of an undersized buffer. */
static size_t wubu_bpe_max_ids(size_t n) { return n * 4u * (size_t)WUBU_NFC_MAX_DECOMP + 8u; }

/* Why this file cannot be encoded faithfully, or NULL when it can. Encode is refused rather than approximated: applying
 * Qwen's rules to another family's vocabulary yields ids that are valid integers and the wrong tokens, which no caller can
 * detect. Decode stays available because it is family-independent -- proved against a GPT-2 vocabulary, whose text round
 * trips through this same table. */
static const char *wubu_bpe_unsupported_reason(const wubu_tok_tables *t) {
    if (!t->pretok_kind || !t->norm_kind) return NULL; /* never classified: a synthetic table, nothing to check against */
    const int qwen = (t->pretok_kind == 1);
    const int gpt2 = (t->pretok_kind == 2);
    if (!qwen && !gpt2) return "unrecognised pre-tokenizer; this encoder implements Qwen's Split pattern and GPT-2's ByteLevel regex";
    /* Each family pairs with one normalizer rule: Qwen declares NFC, GPT-2 declares none. A file that mixes them is a third
     * thing this encoder has not been verified against. */
    if (qwen && t->norm_kind != 1)
        return t->norm_kind == 2 ? "Qwen-style Split with no normalizer; this encoder applies NFC there"
                                 : "normalizer is not NFC";
    if (gpt2 && t->norm_kind != 2)
        return t->norm_kind == 1 ? "ByteLevel regex with an NFC normalizer; not a combination this encoder implements"
                                 : "ByteLevel regex with a normalizer that is neither absent nor NFC";
    if (!t->added_simple)
        return "an added token sets lstrip/rstrip/single_word; this matcher only implements the unflagged case";
    if (t->added_normalized && t->norm_kind == 1)
        return "an added token is matched against normalized text and this file also normalizes (NFC); raw-text matching would differ";
    return NULL;
}

/* Tokenizes `text` with the loaded tables. Returns the number of ids, or WUBU_BPE_ERR_*. */
/* One segment: no added tokens inside it, so it goes through NFC, split and BPE. */
static long wubu_bpe_encode_segment(const wubu_tok_tables *t, const char *text, size_t n, int32_t *ids, size_t max_ids) {
    uint32_t *raw = (uint32_t *)malloc((n + 1) * sizeof *raw);
    size_t *raw_off = (size_t *)malloc((n + 2) * sizeof *raw_off);
    if (!raw || !raw_off) { free(raw); free(raw_off); return -1; }
    long n_raw = wubu_bpe_decode(text, n, raw, raw_off);
    if (n_raw < 0) { free(raw); free(raw_off); return -1; }

    /* NFC first: the reference normalizer is {"type":"NFC"} and combining marks are reordered by it.
     * One input code point can decompose into up to WUBU_NFC_MAX_DECOMP, so the buffer is derived from the generated
     * table rather than from a literal 4 that happens to match it today. */
    size_t cap = (size_t)n_raw * (size_t)WUBU_NFC_MAX_DECOMP + 8u;
    uint32_t *cps = (uint32_t *)malloc(cap * sizeof *cps);
    uint32_t *tmp = (uint32_t *)malloc(cap * sizeof *tmp);
    size_t *offs = (size_t *)calloc(cap + 1u, sizeof *offs);
    char *norm = (char *)malloc(cap * 4u + 8u);
    if (!cps || !tmp || !offs || !norm) { free(raw); free(raw_off); free(cps); free(tmp); free(offs); free(norm); return -1; }

    size_t nc;
    if (t->norm_kind == 1) {
        nc = wubu_nfc(raw, (size_t)n_raw, tmp, cap);
        memcpy(cps, tmp, nc * sizeof *cps);
    } else {
        /* The file declares no normalizer (the GPT-2 family), so the code points are used exactly as they arrive.
         * Applying NFC here would recompose e+U+0301 into a character that vocabulary was never trained to see as one
         * piece -- the ids stay valid and stop matching the reference, which is the failure mode this guard exists for. */
        nc = (size_t)n_raw;
        memcpy(cps, raw, nc * sizeof *cps);
    }
    free(raw); free(raw_off); free(tmp);

    /* re-encode normalized code points to bytes, recording where each one starts */
    size_t blen = 0;
    for (size_t k = 0; k < nc; k++) {
        offs[k] = blen;
        blen += wubu_bpe_put_cp(norm + blen, cps[k]);
    }
    offs[nc] = blen;
    norm[blen] = 0;

    size_t n_ids = 0;
    size_t i = 0;
    while (i < (size_t)nc) {
        size_t glen = (t->pretok_kind == 2) ? wubu_bpe_match_len_gpt2(cps, (size_t)nc, i)
                                            : wubu_bpe_match_len(cps, (size_t)nc, i);
        if (glen == 0) glen = 1;
        /* byte-level symbols for this split */
        size_t b0 = offs[i], b1 = offs[i + glen];
        uint32_t nsym = (uint32_t)(b1 - b0);
        wubu_bpe_sym *sym = (wubu_bpe_sym *)calloc(nsym ? nsym : 1u, sizeof *sym);
        if (!sym) { free(cps); free(offs); free(norm); return -1; }
        wubu_bpe_slab slab;
        wubu_bpe_slab_init(&slab);
        for (uint32_t k = 0; k < nsym; k++) {
            char buf[8];
            size_t l = wubu_bpe_put_cp(buf, wubu_bytelevel_byte_to_cp((unsigned char)norm[b0 + k]));
            sym[k].s = wubu_bpe_slab_alloc(&slab, l + 1u);
            if (!sym[k].s) { wubu_bpe_slab_free(&slab); free(sym); free(cps); free(offs); free(norm); return -1; }
            memcpy(sym[k].s, buf, l);
            sym[k].s[l] = 0;
            sym[k].len = (uint32_t)l;
        }
        if (nsym > 1) wubu_bpe_merge_word(sym, &nsym, &t->merges, &slab);
        for (uint32_t k = 0; k < nsym; k++) {
            int32_t id = -1;
            if (wubu_tok_map_get(&t->vocab, sym[k].s, sym[k].len, &id) != 0) {
                wubu_bpe_slab_free(&slab);
                free(sym); free(cps); free(offs); free(norm);
                return -1;
            }
            if (n_ids >= max_ids) { wubu_bpe_slab_free(&slab); free(sym); free(cps); free(offs); free(norm); return WUBU_BPE_ERR_CAP; }
            ids[n_ids++] = id;
        }
        wubu_bpe_slab_free(&slab);
        free(sym);
        i += glen;
    }
    free(cps);
    free(offs);
    free(norm);
    return (long)n_ids;
}

/* Returns the number of ids, or -1 on error.
 *
 * The reference tokenizer extracts `added_tokens` from the *raw* text before normalizing, so a prompt containing
 * "<|im_start|>" yields that one id (above the model vocab) rather than a dozen byte-level pieces. Segments between
 * added tokens are the only part that gets NFC + pre-tokenization + BPE. */
static long wubu_bpe_encode(const wubu_tok_tables *t, const char *text, size_t n, int32_t *ids, size_t max_ids) {
    if (wubu_bpe_unsupported_reason(t)) return WUBU_BPE_ERR_PATTERN;
    size_t n_ids = 0, seg = 0, p = 0;
    while (p < n) {
        int32_t hit = -1;
        size_t hit_len = 0;
        for (uint32_t a = 0; a < t->n_added; a++) {              /* sorted longest first */
            const wubu_tok_added *ad = &t->added[a];
            if (ad->len && ad->len <= n - p && memcmp(text + p, ad->s, ad->len) == 0) {
                hit = ad->id;
                hit_len = ad->len;
                break;
            }
        }
        if (hit < 0) { p++; continue; }
        if (p > seg) {
            long k = wubu_bpe_encode_segment(t, text + seg, p - seg, ids + n_ids, max_ids - n_ids);
            if (k < 0) return k;   /* preserve CAP (-2) instead of flattening to LOOKUP */
            n_ids += (size_t)k;
        }
        if (n_ids >= max_ids) return WUBU_BPE_ERR_CAP;
        ids[n_ids++] = hit;
        p += hit_len;
        seg = p;
    }
    if (n > seg) {
        long k = wubu_bpe_encode_segment(t, text + seg, n - seg, ids + n_ids, max_ids - n_ids);
        if (k < 0) return k;
        n_ids += (size_t)k;
    }
    return (long)n_ids;
}

#endif /* WUBU_BPE_H */
