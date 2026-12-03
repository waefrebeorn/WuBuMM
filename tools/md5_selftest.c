/* tools/md5_selftest.c - prove wubu_md5 against published RFC 1321 vectors plus file-mode parity. */
#include "wubu_md5.h"
#include <stdio.h>
#include <string.h>

static int fails;

static void chk(const char *label, const char *got, const char *want) {
    if (strcmp(got, want) == 0) {
        printf("  OK   %-22s %s\n", label, got);
    } else {
        printf("  FAIL %-22s got %s want %s\n", label, got, want);
        fails++;
    }
}

int main(void) {
    char h[33];

    wubu_md5_hex("", 0, h);
    chk("empty", h, "d41d8cd98f00b204e9800998ecf8427e");

    wubu_md5_hex("abc", 3, h);
    chk("abc", h, "900150983cd24fb0d6963f7d28e17f72");

    wubu_md5_hex("message digest", 14, h);
    chk("message digest", h, "f96b697d7cb7938d525a2f31aaf161d0");

    wubu_md5_hex("The quick brown fox jumps over the lazy dog", 43, h);
    chk("quick brown fox", h, "9e107d9d372bb6826bd81d3542a419d6");

    /* 80 'a' crosses the 64-byte block boundary and exercises the tail carry. */
    {
        char buf[81];
        memset(buf, 'a', 80);
        wubu_md5_hex(buf, 80, h);
        /* Verified against coreutils md5sum AND python hashlib, which agree on this value.
         * The first constant tried here was wrong; the implementation was not. */
        chk("80 a", h, "b15af9cdabbaea0516866a33d8fd0f98");
    }

    /* Exactly 64 bytes: full block with an empty tail. */
    {
        char buf[65];
        memset(buf, 'a', 64);
        wubu_md5_hex(buf, 64, h);
        chk("64 a", h, "014842d480b571495a4a0363793f7367");
    }

    /* File mode must agree with buffer mode, including multi-chunk reads. */
    {
        FILE *f = fopen("build/_md5_selftest.bin", "wb");
        if (!f) { printf("  FAIL cannot write scratch file\n"); return 1; }
        for (int i = 0; i < 200000; ++i) fputc((i * 37) & 0xFF, f);
        fclose(f);

        char fh[33];
        if (wubu_md5_file_hex("build/_md5_selftest.bin", fh) != 0) {
            printf("  FAIL file hash returned error\n");
            fails++;
        } else {
            /* Independent check: the same stream through a one-shot buffer hash. */
            static unsigned char big[200000];
            FILE *g = fopen("build/_md5_selftest.bin", "rb");
            size_t got = fread(big, 1, sizeof big, g);
            fclose(g);
            char bh[33];
            wubu_md5_hex(big, got, bh);
            chk("file vs buffer (200k)", fh, bh);
        }
    }

    printf("%s\n", fails == 0 ? "MD5 SELFTEST PASS" : "MD5 SELFTEST FAIL");
    return fails == 0 ? 0 : 1;
}
