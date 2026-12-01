/* test_tok_tables.c — gate the two generated tables the Qwen tokenizer port depends on.
 *
 *   1. Unicode classes: src/wubu_unicode_tables.h vs build/uni_ref.bin (Python unicodedata, all 1,114,112 code points)
 *   2. Byte-level alphabet: src/wubu_bytelevel.h vs build/bytelevel_ref.txt (independent pure-Python GPT-2 algorithm),
 *      including the inverse map, so byte -> key character -> byte is exact for all 256 bytes.
 *
 * build: gcc -O2 -std=c11 -I src tests/test_tok_tables.c -o build/test_tok_tables.exe
 * prep : python tools/gen_unicode_tables.py    (writes both reference files into build/)
 * run  : ./build/test_tok_tables.exe [build/]
 *
 * Exit 0 only if every check passes. These are integer comparisons: no tolerance applies.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "wubu_unicode_tables.h"
#include "wubu_bytelevel.h"

static int fail_unicode(const char *dir) {
    char path[1024];
    snprintf(path, sizeof path, "%s/uni_ref.bin", dir);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 2; }

    static unsigned char ref[0x110000];
    size_t got = fread(ref, 1, sizeof ref, f);
    fclose(f);
    if (got != sizeof ref) { fprintf(stderr, "short read: %zu of %zu\n", got, sizeof ref); return 2; }

    unsigned long mismatches = 0, letters = 0, numbers = 0;
    uint32_t first_bad = 0xFFFFFFFFu;
    for (uint32_t cp = 0; cp < 0x110000u; cp++) {
        int L = wubu_uni_is_letter(cp);
        int N = wubu_uni_is_number(cp);
        if (L) letters++;
        if (N) numbers++;
        unsigned char mine = (unsigned char)((L ? 1 : 0) | (N ? 2 : 0));
        if (mine != ref[cp]) {
            if (mismatches == 0) first_bad = cp;
            mismatches++;
        }
    }
    printf("  unicode: %u code points, %lu letters, %lu numbers, mismatches %lu", 0x110000u, letters, numbers, mismatches);
    if (mismatches) printf(" (first U+%04X)", first_bad);
    printf("\n");
    return mismatches ? 1 : 0;
}

static int fail_bytelevel(const char *dir) {
    char path[1024];
    snprintf(path, sizeof path, "%s/bytelevel_ref.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 2; }

    unsigned long bad = 0, checked = 0;
    unsigned b, cp;
    while (fscanf(f, "%u %u", &b, &cp) == 2) {
        if (b > 255u) { fclose(f); fprintf(stderr, "bad reference line\n"); return 2; }
        if (wubu_bytelevel_byte_to_cp(b) != cp) bad++;
        if (wubu_bytelevel_cp_to_byte(cp) != (int)b) bad++;
        checked++;
    }
    fclose(f);
    printf("  byte-level: %lu bytes, %lu round-trip checks, mismatches %lu\n", checked, checked * 2, bad);
    if (checked != 256u) { printf("  byte-level: expected 256 reference rows, got %lu\n", checked); return 1; }
    return bad ? 1 : 0;
}

int main(int argc, char **argv) {
    const char *dir = (argc > 1) ? argv[1] : "build";
    int rc = 0;
    rc |= fail_unicode(dir);
    rc |= fail_bytelevel(dir);
    printf(rc ? "TOKENIZER TABLES: FAIL\n" : "TOKENIZER TABLES: OK\n");
    return rc;
}
