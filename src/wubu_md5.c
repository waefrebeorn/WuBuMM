/* src/wubu_md5.c - MD5 (RFC 1321), C11, self-contained.
 *
 * Only <string.h> and <stdio.h> are needed beyond the header. No allocations, no globals that
 * hold state, so it is safe to call from anywhere including a rollback path.
 */
#include "wubu_md5.h"

#include <stdio.h>
#include <string.h>

static const uint32_t MD5_K[64] = {
    0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu,
    0xf57c0fafu, 0x4787c62au, 0xa8304613u, 0xfd469501u,
    0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu,
    0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u,
    0xf61e2562u, 0xc040b340u, 0x265e5a51u, 0xe9b6c7aau,
    0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
    0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu,
    0xa9e3e905u, 0xfcefa3f8u, 0x676f02d9u, 0x8d2a4c8au,
    0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu,
    0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u,
    0x289b7ec6u, 0xeaa127fau, 0xd4ef3085u, 0x04881d05u,
    0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
    0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u,
    0x655b59c3u, 0x8f0ccc92u, 0xffeff47du, 0x85845dd1u,
    0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u,
    0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u
};

static const uint8_t MD5_S[64] = {
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21
};

static uint32_t rotl32(uint32_t x, unsigned c) {
    return (x << c) | (x >> (32u - c));
}

static uint32_t load_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void md5_block(uint32_t st[4], const uint8_t block[64]) {
    uint32_t m[16];
    for (int i = 0; i < 16; ++i) m[i] = load_le32(block + i * 4);

    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    for (int i = 0; i < 64; ++i) {
        uint32_t f;
        int g;
        if (i < 16)      { f = (b & c) | (~b & d); g = i; }
        else if (i < 32) { f = (d & b) | (~d & c); g = (5 * i + 1) & 15; }
        else if (i < 48) { f = b ^ c ^ d;          g = (3 * i + 5) & 15; }
        else             { f = c ^ (b | ~d);       g = (7 * i) & 15; }

        uint32_t tmp = d;
        d = c;
        c = b;
        b = b + rotl32(a + f + MD5_K[i] + m[g], MD5_S[i]);
        a = tmp;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
}

static void md5_init(uint32_t st[4]) {
    st[0] = 0x67452301u;
    st[1] = 0xefcdab89u;
    st[2] = 0x98badcfeu;
    st[3] = 0x10325476u;
}

static void md5_final(uint32_t st[4], const uint8_t *tail, size_t tail_n, uint64_t total_bits,
                      uint8_t out[16]) {
    uint8_t buf[128];
    size_t n = tail_n;
    memcpy(buf, tail, tail_n);
    buf[n++] = 0x80u;
    while ((n % 64u) != 56u) buf[n++] = 0;
    for (int i = 0; i < 8; ++i) buf[n++] = (uint8_t)((total_bits >> (8 * i)) & 0xFFu);
    for (size_t off = 0; off < n; off += 64) md5_block(st, buf + off);
    for (int i = 0; i < 4; ++i) {
        out[i * 4 + 0] = (uint8_t)(st[i] & 0xFFu);
        out[i * 4 + 1] = (uint8_t)((st[i] >> 8) & 0xFFu);
        out[i * 4 + 2] = (uint8_t)((st[i] >> 16) & 0xFFu);
        out[i * 4 + 3] = (uint8_t)((st[i] >> 24) & 0xFFu);
    }
}

int wubu_md5_buf(const void *data, size_t n, uint8_t out[16]) {
    if (!out) return -1;
    uint32_t st[4];
    md5_init(st);
    const uint8_t *p = (const uint8_t *)data;
    size_t full = n / 64u;
    for (size_t i = 0; i < full; ++i) md5_block(st, p + i * 64u);
    md5_final(st, p + full * 64u, n % 64u, (uint64_t)n * 8u, out);
    return 0;
}

int wubu_md5_file(const char *path, uint8_t out[16]) {
    if (!path || !out) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    uint32_t st[4];
    md5_init(st);
    uint8_t chunk[65536];
    uint64_t total = 0;
    uint8_t tail[64];
    size_t tail_n = 0;

    for (;;) {
        size_t got = fread(chunk, 1, sizeof chunk, f);
        if (got == 0) break;
        total += got;
        size_t off = 0;
        if (tail_n) {
            while (tail_n < 64u && off < got) tail[tail_n++] = chunk[off++];
            if (tail_n == 64u) { md5_block(st, tail); tail_n = 0; }
        }
        while (got - off >= 64u) { md5_block(st, chunk + off); off += 64u; }
        while (off < got) tail[tail_n++] = chunk[off++];
    }
    fclose(f);
    md5_final(st, tail, tail_n, total * 8u, out);
    return 0;
}

static void to_hex(const uint8_t in[16], char out[33]) {
    static const char *hx = "0123456789abcdef";
    for (int i = 0; i < 16; ++i) {
        out[i * 2]     = hx[(in[i] >> 4) & 0xF];
        out[i * 2 + 1] = hx[in[i] & 0xF];
    }
    out[32] = '\0';
}

int wubu_md5_hex(const void *data, size_t n, char out[33]) {
    uint8_t d[16];
    if (wubu_md5_buf(data, n, d) != 0) return -1;
    to_hex(d, out);
    return 0;
}

int wubu_md5_file_hex(const char *path, char out[33]) {
    uint8_t d[16];
    if (wubu_md5_file(path, d) != 0) return -1;
    to_hex(d, out);
    return 0;
}
