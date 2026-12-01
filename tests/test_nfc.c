/* test_nfc.c — gate wubu_nfc.h against Python's unicodedata.
 *
 *   1. digest: FNV-1a over the UTF-8 of NFC([cp]) for all 1,112,064 non-surrogate code points, compared with
 *      build/nfc_digest.txt (which also records the byte total and the count, so a truncation cannot pass).
 *   2. cases: build/nfc_cases.txt hex input -> hex expected, 4000 random base+mark+Hangul combinations.
 *
 * build: gcc -O2 -std=c11 -I src tests/test_nfc.c -o build/test_nfc.exe
 * prep : python tools/gen_nfc_tables.py
 * run  : ./build/test_nfc.exe [build/]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "wubu_nfc.h"

static int enc_utf8(uint32_t cp, unsigned char *d) {
    if (cp < 0x80u) { d[0] = (unsigned char)cp; return 1; }
    if (cp < 0x800u) { d[0] = (unsigned char)(0xC0 | (cp >> 6)); d[1] = (unsigned char)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000u) { d[0] = (unsigned char)(0xE0 | (cp >> 12)); d[1] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F)); d[2] = (unsigned char)(0x80 | (cp & 0x3F)); return 3; }
    d[0] = (unsigned char)(0xF0 | (cp >> 18)); d[1] = (unsigned char)(0x80 | ((cp >> 12) & 0x3F));
    d[2] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F)); d[3] = (unsigned char)(0x80 | (cp & 0x3F)); return 4;
}

static uint32_t fnv(const unsigned char *b, int n, uint32_t h) {
    for (int i = 0; i < n; i++) { h ^= b[i]; h *= 16777619u; }
    return h;
}

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* hex utf-8 -> code points */
static size_t hex_to_cps(const char *hex, uint32_t *out, size_t cap) {
    size_t hl = strlen(hex);
    if (hl % 2) return (size_t)-1;
    unsigned char buf[4096];
    size_t bn = hl / 2;
    if (bn > sizeof buf) return (size_t)-1;
    for (size_t i = 0; i < bn; i++) {
        int hi = hexval(hex[i * 2]), lo = hexval(hex[i * 2 + 1]);
        if (hi < 0 || lo < 0) return (size_t)-1;
        buf[i] = (unsigned char)((hi << 4) | lo);
    }
    size_t n = 0, i = 0;
    while (i < bn) {
        unsigned char b = buf[i];
        uint32_t cp;
        size_t len;
        if (b < 0x80u) { cp = b; len = 1; }
        else if ((b & 0xE0u) == 0xC0u) { cp = b & 0x1Fu; len = 2; }
        else if ((b & 0xF0u) == 0xE0u) { cp = b & 0x0Fu; len = 3; }
        else { cp = b & 0x07u; len = 4; }
        if (i + len > bn) return (size_t)-1;
        for (size_t k = 1; k < len; k++) cp = (cp << 6) | (buf[i + k] & 0x3Fu);
        if (n >= cap) return (size_t)-1;
        out[n++] = cp;
        i += len;
    }
    return n;
}

int main(int argc, char **argv) {
    const char *dir = (argc > 1) ? argv[1] : "build";
    char path[1024];
    int rc = 0;

    /* ---- digest ---- */
    snprintf(path, sizeof path, "%s/nfc_digest.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 2; }
    unsigned ref_digest = 0;
    long ref_bytes = 0, ref_count = 0;
    if (fscanf(f, "%x %ld %ld", &ref_digest, &ref_bytes, &ref_count) != 3) { fclose(f); fprintf(stderr, "bad digest file\n"); return 2; }
    fclose(f);

    uint32_t h = 2166136261u;
    long total_bytes = 0, count = 0;
    static uint32_t cp[16], out[64];
    for (uint32_t c = 0; c < 0x110000u; c++) {
        if (c >= 0xD800u && c <= 0xDFFFu) continue;
        cp[0] = c;
        size_t m = wubu_nfc(cp, 1, out, 64);
        /* a single code point may legitimately normalize to several (e.g. U+0344 is an exclusion) */
        for (size_t k = 0; k < m; k++) {
            unsigned char d[8];
            int len = enc_utf8(out[k], d);
            h = fnv(d, len, h);
            total_bytes += len;
        }
        count++;
    }
    printf("  digest: %zu code points, %ld bytes, fnv %08x (ref %08x, %ld bytes, %ld cps)\n",
           (size_t)count, total_bytes, h, ref_digest, ref_bytes, ref_count);
    if ((uint32_t)h != ref_digest || total_bytes != ref_bytes || count != ref_count) { printf("  digest: MISMATCH\n"); rc = 1; }

    /* ---- cases ---- */
    snprintf(path, sizeof path, "%s/nfc_cases.txt", dir);
    f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 2; }
    static char in_hex[8192], want_hex[8192];
    long cases = 0, good = 0;
    while (fscanf(f, "%8191s %8191s", in_hex, want_hex) == 2) {
        static uint32_t in[2048], want[2048], o[8192];
        size_t ni = hex_to_cps(in_hex, in, 2048);
        size_t nw = hex_to_cps(want_hex, want, 2048);
        if (ni == (size_t)-1 || nw == (size_t)-1) { cases++; continue; }
        size_t m = wubu_nfc(in, ni, o, 8192);
        cases++;
        int ok = (m == nw);
        for (size_t i = 0; ok && i < nw; i++) if (o[i] != want[i]) ok = 0;
        if (ok) good++;
        else if (rc == 0) printf("  case: %s -> wrong (%zu cps, want %zu)\n", in_hex, m, nw);
    }
    fclose(f);
    printf("  cases: %ld/%ld\n", good, cases);
    if (good != cases || cases == 0) rc = 1;

    printf(rc ? "NFC: FAIL\n" : "NFC: OK\n");
    return rc;
}
