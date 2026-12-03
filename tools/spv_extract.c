/* tools/spv_extract.c - C11 port of tools/spv_extract.py.
 *
 *   spv_extract <header.h> <out.spv>        extract the module bytes
 *   spv_extract --audit <header.h> ...      report LocalSize / shared memory per header
 *
 * Two deliberate differences from the Python original:
 *
 * 1. It reads BOTH header shapes. The Python matched only two-hex-digit tokens, so on a word-form
 *    header ("static const uint32_t x_shader[] = { 0x07230203, ...") it returned nothing and the
 *    audit silently reported "(no byte array)". Half this tree is word-form.
 *
 * 2. It reads the facts straight out of the SPIR-V binary instead of shelling out to spirv-dis and
 *    regexing the disassembly. LocalSize is OpExecutionMode/17; shared memory is OpVariable with
 *    storage class Workgroup. That removes a tool dependency, removes a temp file, and removes a
 *    text parser that breaks when the disassembler renames an id.
 *
 * usage:
 *   spv_extract src/vulkan/rmsnorm_generic_shader.h build/rn_gen.spv
 *   spv_extract --audit src/vulkan/*_shader.h
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define SPV_MAGIC     0x07230203u
#define OP_EXEC_MODE  16u /* OpCapability is 17 - matching 17 made every module report its capability instead */
#define OP_VARIABLE   59u
#define MODE_LOCALSIZE 17u
#define SC_WORKGROUP  4u
#define SC_PRIVATE    6u

typedef struct {
    unsigned char *bytes;
    size_t n;
} blob_t;

static int is_hex(int c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
static int hexval(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return c - 'A' + 10;
}

/* Pull every 0x-literal out of the array body. Handles 2-digit (byte form) and 8-digit (word
 * form) tokens; anything else is ignored, exactly like a hex literal the compiler would reject. */
static blob_t extract_header(const char *path) {
    blob_t out = { NULL, 0 };
    FILE *f = fopen(path, "rb");
    if (!f) return out;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return out; }
    char *text = (char *)malloc((size_t)sz + 1);
    if (!text) { fclose(f); return out; }
    size_t got = fread(text, 1, (size_t)sz, f);
    fclose(f);
    text[got] = '\0';

    /* start after the opening brace so the "0x" in a comment above the array cannot be picked up */
    char *brace = strchr(text, '{');
    char *p = brace ? brace : text;

    size_t cap = 4096, n = 0;
    unsigned char *buf = (unsigned char *)malloc(cap);
    if (!buf) { free(text); return out; }

    while ((p = strstr(p, "0x")) != NULL) {
        p += 2;
        /* read the hex run */
        size_t digits = 0;
        while (is_hex((unsigned char)p[digits])) digits++;
        if (digits == 2) {
            if (n + 1 > cap) { cap *= 2; buf = (unsigned char *)realloc(buf, cap); }
            buf[n++] = (unsigned char)((hexval(p[0]) << 4) | hexval(p[1]));
        } else if (digits == 8) {
            uint32_t w = 0;
            for (size_t i = 0; i < 8; ++i) w = (w << 4) | (uint32_t)hexval(p[i]);
            if (n + 4 > cap) { cap *= 2; buf = (unsigned char *)realloc(buf, cap); }
            buf[n++] = (unsigned char)(w & 0xFFu);
            buf[n++] = (unsigned char)((w >> 8) & 0xFFu);
            buf[n++] = (unsigned char)((w >> 16) & 0xFFu);
            buf[n++] = (unsigned char)((w >> 24) & 0xFFu);
        }
        p += digits;
    }
    free(text);
    /* A header with no array (or only a size literal) yields nothing usable. */
    if (n < 20 || (n % 4) != 0) { free(buf); return out; }
    out.bytes = buf;
    out.n = n;
    return out;
}

typedef struct {
    int have_local;
    unsigned lx, ly, lz;
    int shared_vars;
    int private_vars;
    unsigned version_major, version_minor;
    size_t bytes;
    const char *error;
} audit_t;

static audit_t audit_blob(const blob_t *b) {
    audit_t a;
    memset(&a, 0, sizeof a);
    a.bytes = b->n;
    if (b->n < 20) { a.error = "too small to be SPIR-V"; return a; }

    uint32_t *w = (uint32_t *)b->bytes; /* header is 4-byte aligned by construction */
    if (w[0] != SPV_MAGIC) { a.error = "bad SPIR-V magic"; return a; }
    a.version_major = (w[1] >> 16) & 0xFFu;
    a.version_minor = (w[1] >> 8) & 0xFFu;

    size_t words = b->n / 4;
    for (size_t i = 5; i < words;) {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words) break;
        if (op == OP_EXEC_MODE && wc >= 6) {
            /* OpExecutionMode <entry> <mode> <literals...> */
            if (w[i + 2] == MODE_LOCALSIZE) {
                a.have_local = 1;
                a.lx = w[i + 3];
                a.ly = w[i + 4];
                a.lz = w[i + 5];
            }
        } else if (op == OP_VARIABLE && wc >= 4) {
            /* OpVariable <type> <id> <storage class> */
            uint32_t sc = w[i + 3];
            if (sc == SC_WORKGROUP) a.shared_vars++;
            else if (sc == SC_PRIVATE) a.private_vars++;
        }
        i += wc;
    }
    return a;
}

static const char *basename_of(const char *p) {
    const char *s = p;
    for (const char *q = p; *q; ++q) if (*q == '/' || *q == '\\') s = q + 1;
    return s;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        printf("usage: spv_extract <header.h> <out.spv>\n"
               "       spv_extract --audit <header.h> ...\n");
        return 1;
    }

    if (strcmp(argv[1], "--audit") == 0) {
        if (argc < 3) { printf("--audit needs at least one header\n"); return 1; }
        for (int i = 2; i < argc; ++i) {
            blob_t b = extract_header(argv[i]);
            if (!b.bytes) {
                printf("%-44s (no SPIR-V array found)\n", basename_of(argv[i]));
                continue;
            }
            audit_t a = audit_blob(&b);
            if (a.error) {
                printf("%-44s ERROR %s\n", basename_of(argv[i]), a.error);
                free(b.bytes);
                continue;
            }
            const char *verdict;
            if (!a.have_local)                       verdict = "no LocalSize declared";
            else if (a.lx > 1 && a.shared_vars > 0)  verdict = "block-per-row (shared reduction) - good";
            else if (a.lx > 1)                       verdict = "no shared reduction - check for serial per-thread loop";
            else                                     verdict = "LocalSize 1 - one thread per workgroup";
            printf("%-44s SPIR-V %u.%u LocalSize=%u,%u,%u shared=%d private=%d (%zu B)  %s\n",
                   basename_of(argv[i]), a.version_major, a.version_minor,
                   a.have_local ? a.lx : 0, a.have_local ? a.ly : 0, a.have_local ? a.lz : 0,
                   a.shared_vars, a.private_vars, a.bytes, verdict);
            free(b.bytes);
        }
        return 0;
    }

    if (argc != 3) {
        printf("usage: spv_extract <header.h> <out.spv> | --audit <headers...>\n");
        return 1;
    }
    blob_t b = extract_header(argv[1]);
    if (!b.bytes) { printf("no SPIR-V array found in %s\n", argv[1]); return 1; }
    FILE *o = fopen(argv[2], "wb");
    if (!o) { free(b.bytes); printf("cannot write %s\n", argv[2]); return 1; }
    size_t wrote = fwrite(b.bytes, 1, b.n, o);
    fclose(o);
    free(b.bytes);
    if (wrote != b.n) { printf("short write to %s\n", argv[2]); return 1; }
    printf("wrote %zu bytes to %s\n", b.n, argv[2]);
    return 0;
}
