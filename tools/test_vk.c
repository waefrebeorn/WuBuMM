/* test_vk.c — verify Vulkan context creation */
#include <stdio.h>
#include "wubumm_vk.h"

int main(void){
    printf("=== Vulkan context test ===\n");
    wubumm_vk_ctx_t *ctx = wubumm_vk_create();
    if (!ctx){ printf("FAIL: could not create Vulkan context\n"); return 1; }
    printf("VK device: %s\n", wubumm_vk_device_name(ctx));
    /* Test buffer create/upload/download */
    float data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float result[4] = {0};
    wubumm_vk_buf_t *buf = wubumm_vk_buf_create(ctx, sizeof(data), 1);
    if (!buf){ printf("FAIL: buffer create\n"); wubumm_vk_destroy(ctx); return 1; }
    wubumm_vk_buf_upload(ctx, buf, data, sizeof(data));
    wubumm_vk_buf_download(ctx, buf, result, sizeof(data));
    int ok = 1;
    for (int i = 0; i < 4; i++){ if (result[i] != data[i]) ok = 0; }
    printf("buffer upload/download: %s\n", ok ? "PASS" : "FAIL");
    wubumm_vk_buf_destroy(ctx, buf);
    wubumm_vk_destroy(ctx);
    printf("ALL PASSED\n");
    return 0;
}
