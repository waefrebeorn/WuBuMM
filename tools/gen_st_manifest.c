/* tools/gen_st_manifest.c — emit a line-per-tensor manifest from a .safetensors header.
 *
 * The FP8 text encoder (src/wubumm_qwen3vl_4b_textenc.c) reads a manifest with one tensor per line:
 *     {"name":"...","dtype":"F8_E4M3","shape":[a,b],"data_offsets":[start,end]}
 * A stock safetensors header is a single JSON line, so it cannot be fed in directly. This tool
 * reformats it. It exists so the encoder can be driven without Python, per the standing order.
 *
 * Build: cc -std=c11 -O2 -Wall -Wextra -Werror tools/gen_st_manifest.c -o build/gen_st_manifest.exe
 * Usage: gen_st_manifest <model.safetensors> <out.manifest.json>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static int read_header(const char *path, char **out, uint64_t *hlen)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen"); return -1; }
    uint64_t n = 0;
    if (fread(&n, 8, 1, f) != 1) { fclose(f); return -1; }
    if (n == 0 || n > (uint64_t)1 << 30) { fprintf(stderr, "implausible header length %llu\n",
                                                  (unsigned long long)n); fclose(f); return -1; }
    char *buf = malloc((size_t)n + 1);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return -1; }
    buf[n] = 0;
    fclose(f);
    /* Compact out whitespace outside strings: some checkpoints pretty-print the header
     * ('{"dtype": "BF16", "shape": ...}') and the parser below matches compact JSON, so a
     * spaced header silently yields zero tensors. Tensor names never contain spaces. */
    {
        char *w = buf;
        int in_str = 0;
        for (char *r = buf; *r; r++) {
            if (*r == '"') in_str = !in_str;
            if (!in_str && (*r == ' ' || *r == '\t' || *r == '\n' || *r == '\r')) continue;
            *w++ = *r;
        }
        *w = 0;
        n = (uint64_t)(w - buf);
    }
    *out = buf;
    *hlen = n;
    return 0;
}

/* Copy the quoted string starting at p (p points at the opening quote) into dst. */
static int take_string(const char *p, char *dst, size_t cap, const char **endp)
{
    if (*p != '"') return -1;
    p++;
    size_t i = 0;
    while (*p && *p != '"') {
        if (i + 1 >= cap) return -1;
        dst[i++] = *p++;
    }
    if (*p != '"') return -1;
    dst[i] = 0;
    *endp = p + 1;
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s <model.safetensors> <out.json>\n", argv[0]); return 1; }

    char *hdr = NULL;
    uint64_t hlen = 0;
    if (read_header(argv[1], &hdr, &hlen) != 0) return 1;

    FILE *o = fopen(argv[2], "wb");
    if (!o) { perror("fopen out"); free(hdr); return 1; }

    long count = 0;
    const char *p = hdr;
    while ((p = strstr(p, "{\"dtype\":")) != NULL) {
        /* back up to the key that owns this object: the nearest preceding '"' pair */
        const char *q = p;
        while (q > hdr && *q != '"') q--;
        const char *name_end = q;
        const char *name_start = q;
        if (name_end >= hdr && *name_end == '"') {
            name_start = name_end - 1;
            while (name_start > hdr && *name_start != '"') name_start--;
        }
        if (name_start == name_end || *name_start != '"') { p++; continue; }

        char name[512];
        /* name_start points at the opening quote; copy up to name_end */
        size_t nl = (size_t)(name_end - name_start - 1);
        if (nl >= sizeof name) { fprintf(stderr, "name too long\n"); break; }
        memcpy(name, name_start + 1, nl);
        name[nl] = 0;

        const char *r = p + 1;
        char dtype[32] = {0};
        long shape[8]; int nd = 0;
        long long off[2] = { -1, -1 };

        const char *d = strstr(r, "\"dtype\":\"");
        if (!d) break;
        if (take_string(d + 8, dtype, sizeof dtype, &r) != 0) break;

        const char *s = strstr(r, "\"shape\":[");
        if (!s) break;
        s += 9;
        while (*s && *s != ']' && nd < 8) {
            while (*s == ' ' || *s == ',') s++;
            if (*s == ']') break;
            shape[nd++] = strtol(s, (char **)&s, 10);
        }
        const char *e = strstr(s, "]");
        if (!e) break;

        const char *doff = strstr(e, "\"data_offsets\":[");
        if (!doff) break;
        doff += 16;
        off[0] = strtoll(doff, (char **)&doff, 10);
        while (*doff == ' ' || *doff == ',') doff++;
        off[1] = strtoll(doff, (char **)&doff, 10);
        if (off[0] < 0 || off[1] < off[0]) break;

        fprintf(o, "{\"name\":\"%s\",\"dtype\":\"%s\",\"shape\":[", name, dtype);
        for (int i = 0; i < nd; i++) fprintf(o, "%s%ld", i ? "," : "", shape[i]);
        fprintf(o, "],\"data_offsets\":[%lld,%lld]}\n", off[0], off[1]);
        count += 1;

        const char *close = strchr(doff, '}');
        p = close ? close + 1 : doff;
    }

    fclose(o);
    free(hdr);
    printf("tensors written: %ld -> %s\n", count, argv[2]);
    return count > 0 ? 0 : 1;
}
