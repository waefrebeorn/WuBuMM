#include <stdio.h>
#include "src/wubumm_vk2.h"

int main(int argc, char **argv) {
    fprintf(stderr, "STEP 1\n"); fflush(stderr);
    wubumm_vk_ctx_t *vk = wubumm_vk2_create();
    fprintf(stderr, "STEP 2\n"); fflush(stderr);
    if (!vk) { fprintf(stderr, "VK NULL\n"); return 1; }
    fprintf(stderr, "STEP 3: %s\n", wubumm_vk_device_name(vk)); fflush(stderr);
    
    /* Try creating one buffer */
    fprintf(stderr, "Creating buffer...\n"); fflush(stderr);
    wubumm_vk_buf_t *buf = wubumm_vk_buf_create(vk, 1024*1024, 0);
    fprintf(stderr, "Buffer created: %p\n", (void*)buf); fflush(stderr);
    
    wubumm_vk2_destroy(vk);
    fprintf(stderr, "DONE\n");
    return 0;
}
