#include <stdio.h>
#include "src/wubumm_vk2.h"

int main() {
    fprintf(stderr, "TEST: starting\n");
    fflush(stderr);
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    if (!vk) { fprintf(stderr, "TEST: vk create failed\n"); return 1; }
    fprintf(stderr, "TEST: vk created OK, device=%s\n", wubumm_vk_device_name(vk));
    wubumm_vk2_destroy(vk);
    fprintf(stderr, "TEST: done\n");
    return 0;
}
