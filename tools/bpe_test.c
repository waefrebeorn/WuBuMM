/* bpe_test.c — encode a string and print ids + decoded tokens (tokenizer smoke test). */
#include "wubumm_qwen_bpe.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s tokenizer.json \"text...\"\n", argv[0]); return 2; }
    wubumm_bpe *b = wubumm_bpe_load(argv[1]);
    if (!b) return 1;
    int ids[512];
    const int n = wubumm_bpe_encode(b, argv[2], ids, 512);
    if (n < 0) { fprintf(stderr, "encode failed\n"); return 1; }
    printf("n=%d\nids:", n);
    for (int i = 0; i < n; i++) printf(" %d", ids[i]);
    printf("\ntokens:");
    for (int i = 0; i < n; i++) {
        const char *t = wubumm_bpe_token(b, ids[i]);
        printf(" [%s]", t ? t : "?");
    }
    printf("\n");
    wubumm_bpe_free(b);
    return 0;
}
