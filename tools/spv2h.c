/* tools/spv2h.c - embed a SPIR-V module as a C header. C11 port of tools/spv2h.py.
 *
 * The repo contains two header shapes and they are NOT interchangeable, which is why this
 * tool rewrites a header IN PLACE in whichever shape it already has instead of imposing one:
 *
 *   word form   static const uint32_t <name>_shader[] = { 0x07230203, ... };
 *               static const size_t   <name>_shader_size = <bytes>;
 *
 *   byte form   static const unsigned char <name>_shader_data[] = { 0x03, 0x02, ... };
 *               static const size_t   <name>_shader_size = <bytes>;
 *
 * Both emit the size as a literal byte count, not sizeof(), because that is what the
 * existing generated headers do and a mistake here breaks the build's include users.
 *
 * Usage:  spv2h <module.spv> <out_shader.h>
 *
 * Exit codes: 0 ok, 1 bad module, 2 usage, 3 io error.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <ctype.h>

#define SPV_MAGIC 0x07230203u

static unsigned char *read_all(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    unsigned char *b = (unsigned char *)malloc((size_t)sz + 1u);
    if (!b) { fclose(f); return NULL; }
    size_t got = fread(b, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) { free(b); return NULL; }
    b[sz] = 0;
    *out_n = (size_t)sz;
    return b;
}

static uint32_t rd_le32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* "src/vulkan/clamp.spv" -> "clamp". Handles both / and \ separators. */
static void stem_of(const char *path, char *buf, size_t cap) {
    const char *base = path;
    for (const char *p = path; *p; ++p) if (*p == '/' || *p == '\\') base = p + 1;
    size_t i = 0;
    while (base[i] && base[i] != '.' && i + 1 < cap) { buf[i] = base[i]; ++i; }
    buf[i] = 0;
    if (i == 0 && cap > 1) { buf[0] = 'x'; buf[1] = 0; }
}

/* Copies the first line of an existing header verbatim (the "// Auto-generated from X" comment).
 * The generated headers name the SOURCE shader (.comp / .slang), not the .spv, so regenerating
 * must not rewrite that line - it is the only thing that differs from the committed output.
 * Returns 1 when a first line was read. */
static int read_first_line(const char *path, char *buf, size_t cap) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    size_t i = 0;
    int c;
    while ((c = fgetc(f)) != EOF && c != '\n' && i + 1 < cap) {
        if (c != '\r') buf[i++] = (char)c;
    }
    buf[i] = 0;
    fclose(f);
    return i > 0;
}

/* Returns 1 when the existing destination header is the byte-array shape, 0 otherwise.
 * A destination that does not exist yet gets the word shape (the form spv2h.py produced). */
static int existing_is_byte_shape(const char *path) {
    size_t n = 0;
    unsigned char *b = read_all(path, &n);
    if (!b) return 0;
    int byte_shape = (strstr((const char *)b, "_shader_data[") != NULL) ? 1 : 0;
    free(b);
    return byte_shape;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <module.spv> <out_shader.h>\n", argv[0]);
        return 2;
    }
    const char *spv_path = argv[1];
    const char *hdr_path = argv[2];

    size_t n = 0;
    unsigned char *blob = read_all(spv_path, &n);
    if (!blob) {
        fprintf(stderr, "ERROR: cannot read %s\n", spv_path);
        return 3;
    }
    if (n == 0 || (n % 4u) != 0u) {
        fprintf(stderr, "ERROR: %s length %zu is not a multiple of 4\n", spv_path, n);
        free(blob);
        return 1;
    }
    if (rd_le32(blob) != SPV_MAGIC) {
        fprintf(stderr, "ERROR: %s is not a SPIR-V module (bad magic, first word 0x%08x)\n",
                spv_path, rd_le32(blob));
        free(blob);
        return 1;
    }

    char stem[256];
    stem_of(spv_path, stem, sizeof stem);
    int byte_shape = existing_is_byte_shape(hdr_path);
    /* Must be read BEFORE the destination is opened for writing, which truncates it. */
    char first[512];
    int have_first = read_first_line(hdr_path, first, sizeof first);

    FILE *o = fopen(hdr_path, "wb");
    if (!o) {
        fprintf(stderr, "ERROR: cannot write %s\n", hdr_path);
        free(blob);
        return 3;
    }

    /* Preserve the header's own provenance comment when it already exists; only synthesise one
     * for a brand-new header. The committed headers name the .comp/.slang source, not the .spv. */
    if (have_first && strncmp(first, "//", 2) == 0) {
        fprintf(o, "%s\r\n", first);
    }
    /* No comment when the header never had one (final_layer2 is like this). Inventing a line
     * shifts every subsequent line and turns a no-op regen into a diff. */

    const size_t words = n / 4u;
    if (byte_shape) {
        fprintf(o, "static const unsigned char %s_shader_data[] = {\r\n", stem);
        /* The committed byte-shaped headers keep the entire array on ONE line, each byte
         * followed by ", " including the last one. Wrapping it would be a diff on every regen. */
        fputs("    ", o);
        for (size_t i = 0; i < n; ++i) {
            /* Separator only between bytes: the committed headers end with the last byte. */
            if (i + 1u < n) fprintf(o, "0x%02x, ", blob[i]);
            else            fprintf(o, "0x%02x", blob[i]);
        }
        fputs("\r\n", o);
    } else {
        fprintf(o, "static const uint32_t %s_shader[] = {\r\n", stem);
        for (size_t w = 0; w < words; ++w) {
            if ((w % 8u) == 0u) fputs("    ", o);
            /* Trailing comma after the final word too: that is what the committed headers do. */
            fprintf(o, "0x%08x,", rd_le32(blob + w * 4u));
            if ((w % 8u) == 7u || w + 1u == words) fputs("\r\n", o);
            else fputs(" ", o);
        }
    }
    fprintf(o, "};\r\n");
    /* Literal byte count, matching the generated headers already in the tree. */
    fprintf(o, "static const size_t %s_shader_size = %zu;\r\n", stem, n);

    if (fclose(o) != 0) {
        fprintf(stderr, "ERROR: write failed for %s\n", hdr_path);
        free(blob);
        return 3;
    }
    printf("wrote %s (%zu bytes, %zu words, %s shape)\n",
           hdr_path, n, words, byte_shape ? "byte" : "word");
    free(blob);
    return 0;
}
