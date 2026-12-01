/* wubu_nfc.h — Unicode NFC in C11, table-driven, no ICU.
 *
 * Three passes over a code point array, as the standard defines it:
 *   1. full canonical decomposition (recursive; Hangul handled arithmetically)
 *   2. canonical ordering: stable sort of each combining run by combining class
 *   3. canonical composition with the blocking rule, again arithmetic for Hangul
 *
 * The Qwen tokenizer's normalizer is {"type":"NFC"}, so this runs before pre-tokenization; without it, "e" + U+0301
 * tokenizes differently from "é" and combining marks come out in the wrong order.
 */
#ifndef WUBU_NFC_H
#define WUBU_NFC_H

#include <stdint.h>
#include <stdlib.h>
#include "wubu_nfc_tables.h"

static const uint32_t WUBU_NFC_SBASE = 0xAC00u, WUBU_NFC_LBASE = 0x1100u, WUBU_NFC_VBASE = 0x1161u,
                       WUBU_NFC_TBASE = 0x11A7u, WUBU_NFC_LCOUNT = 19u, WUBU_NFC_VCOUNT = 21u, WUBU_NFC_TCOUNT = 28u,
                       WUBU_NFC_NCOUNT = 588u, WUBU_NFC_SCOUNT = 11172u;

static uint8_t wubu_nfc_ccc_of(uint32_t cp) {
    if (cp < 0x300u) return 0;
    unsigned lo = 0, hi = (unsigned)WUBU_NFC_N_CCCS;
    while (lo < hi) {
        unsigned mid = lo + (hi - lo) / 2u;
        if (cp < wubu_nfc_cccs[mid].cp) hi = mid;
        else if (cp > wubu_nfc_cccs[mid].cp) lo = mid + 1u;
        else return wubu_nfc_cccs[mid].ccc;
    }
    return 0;
}

/* Appends the full canonical decomposition of cp to out. Returns the new length. */
static size_t wubu_nfc_decompose_cp(uint32_t cp, uint32_t *out, size_t n, size_t cap) {
    if (cp >= WUBU_NFC_SBASE && cp < WUBU_NFC_SBASE + WUBU_NFC_SCOUNT) {
        uint32_t s = cp - WUBU_NFC_SBASE;
        if (n + 3 > cap) return n;
        out[n++] = WUBU_NFC_LBASE + s / WUBU_NFC_NCOUNT;
        out[n++] = WUBU_NFC_VBASE + (s % WUBU_NFC_NCOUNT) / WUBU_NFC_TCOUNT;
        if (s % WUBU_NFC_TCOUNT) out[n++] = WUBU_NFC_TBASE + s % WUBU_NFC_TCOUNT;
        return n;
    }
    unsigned lo = 0, hi = (unsigned)WUBU_NFC_N_DECOMPS;
    while (lo < hi) {
        unsigned mid = lo + (hi - lo) / 2u;
        if (cp < wubu_nfc_decomps[mid].cp) hi = mid;
        else if (cp > wubu_nfc_decomps[mid].cp) lo = mid + 1u;
        else {
            const wubu_nfc_decomp *d = &wubu_nfc_decomps[mid];
            for (unsigned k = 0; k < d->len; k++)
                n = wubu_nfc_decompose_cp(wubu_nfc_pool[d->off + k], out, n, cap);
            return n;
        }
    }
    if (n < cap) out[n++] = cp;
    return n;
}

/* Canonical ordering: stable insertion sort of each run of non-starters by combining class. */
static void wubu_nfc_order(uint32_t *cp, size_t n) {
    for (size_t i = 1; i < n; i++) {
        uint8_t cc = wubu_nfc_ccc_of(cp[i]);
        if (cc == 0) continue;
        size_t j = i;
        while (j > 0) {
            uint8_t prev = wubu_nfc_ccc_of(cp[j - 1]);
            if (prev == 0 || prev <= cc) break;
            uint32_t t = cp[j]; cp[j] = cp[j - 1]; cp[j - 1] = t;
            j--;
        }
    }
}

static int wubu_nfc_find_pair(uint32_t a, uint32_t b, uint32_t *out) {
    unsigned lo = 0, hi = (unsigned)WUBU_NFC_N_PAIRS;
    while (lo < hi) {
        unsigned mid = lo + (hi - lo) / 2u;
        const wubu_nfc_pair *p = &wubu_nfc_pairs[mid];
        if (a < p->a || (a == p->a && b < p->b)) hi = mid;
        else if (a > p->a || (a == p->a && b > p->b)) lo = mid + 1u;
        else { *out = p->cp; return 1; }
    }
    return 0;
}

static int wubu_nfc_compose_pair(uint32_t a, uint32_t b, uint32_t *out) {
    /* Hangul: L + V -> LV, LV + T -> LVT */
    if (a >= WUBU_NFC_LBASE && a < WUBU_NFC_LBASE + WUBU_NFC_LCOUNT && b >= WUBU_NFC_VBASE &&
        b < WUBU_NFC_VBASE + WUBU_NFC_VCOUNT) {
        *out = WUBU_NFC_SBASE + ((a - WUBU_NFC_LBASE) * WUBU_NFC_VCOUNT + (b - WUBU_NFC_VBASE)) * WUBU_NFC_TCOUNT;
        return 1;
    }
    if (a >= WUBU_NFC_SBASE && a < WUBU_NFC_SBASE + WUBU_NFC_SCOUNT && ((a - WUBU_NFC_SBASE) % WUBU_NFC_TCOUNT) == 0 &&
        b > WUBU_NFC_TBASE && b < WUBU_NFC_TBASE + WUBU_NFC_TCOUNT) {
        *out = a + (b - WUBU_NFC_TBASE);
        return 1;
    }
    return wubu_nfc_find_pair(a, b, out);
}

/* Normalizes cp[0..n) to NFC. Returns the new length, or (size_t)-1 on allocation failure.
 * `out` must have room for 4*n + 8 code points. */
static size_t wubu_nfc(uint32_t *cp, size_t n, uint32_t *out, size_t cap) {
    if (n == 0) return 0;
    size_t m = 0;
    for (size_t i = 0; i < n; i++) m = wubu_nfc_decompose_cp(cp[i], out, m, cap);
    wubu_nfc_order(out, m);

    /* canonical composition with the blocking rule */
    if (m == 0) return 0;
    size_t starter = 0;          /* index of the last starter seen (always a starter at 0 after ordering) */
    uint8_t last_cc = 0;
    size_t w = 1;
    for (size_t i = 1; i < m; i++) {
        uint32_t ch = out[i];
        uint8_t cc = wubu_nfc_ccc_of(ch);
        uint32_t composed;
        int blocked = (last_cc != 0 && last_cc >= cc);
        if (!blocked && wubu_nfc_compose_pair(out[starter], ch, &composed)) {
            out[starter] = composed;
            /* last_cc unchanged: the composed char replaces the starter */
            continue;
        }
        if (cc == 0) starter = w;
        last_cc = cc;
        out[w++] = ch;
    }
    return w;
}

#endif /* WUBU_NFC_H */
