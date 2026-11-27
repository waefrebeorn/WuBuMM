#include <stdio.h>
#include <stdlib.h>
#include "src/wubumm_safetensors.h"

int main(int argc, char **argv) {
    wubumm_st_t *st = wubumm_st_open(argv[1]);
    if (!st) { printf("Failed to open %s\n", argv[1]); return 1; }

    const st_tensor_info_t *ti = wubumm_st_find(st, "video_patch_proj.weight");
    if (!ti) { printf("Key not found\n"); return 1; }

    printf("video_patch_proj.weight:\n");
    printf("  ndim: %d, dtype: %d, offset: %ld, size: %ld\n", ti->ndim, ti->dtype, (long)ti->offset, (long)ti->size);
    printf("  shape: ");
    for (int i = 0; i < ti->ndim; i++) printf("%ld ", (long)ti->shape[i]);
    printf("\n");

    // Check what dtype it is (F16=2, F32=0, BF16=3, I8=4)
    printf("  dtype code: %d (0=F31, 2=F16, 3=BF16, 4=I8)\n", ti->dtype);

    // Read first 10 bytes
    const uint8_t *raw = st->data + st->data_offset + ti->offset;
    printf("  first 20 bytes: ");
    for (int i = 0; i < 20; i++) printf("%02x ", raw[i]);
    printf("\n");

    // Try loading as F32
    int64_t elem_count = 1;
    for (int i = 0; i < ti->ndim; i++) elem_count *= ti->shape[i];
    float *buf = malloc(elem_count * sizeof(float));
    int rc = wubumm_st_get_f32_direct(st, "video_patch_proj.weight", buf, elem_count);
    printf("  wubumm_st_get_f32_direct returned: %d\n", rc);
    if (rc == 0) {
        printf("  first 10 values: ");
        for (int i = 0; i < 10; i++) printf("%.6f ", buf[i]);
        printf("\n");
        printf("  value range: [%.6f, %.6f]\n", buf[0], buf[0]);
        float vmin=1e30f, vmax=-1e30f;
        for (int i = 0; i < elem_count; i++) {
            if (buf[i] < vmin) vmin = buf[i];
            if (buf[i] > vmax) vmax = buf[i];
        }
        printf("  full range: [%.6f, %.6f]\n", vmin, vmax);
    }

    free(buf);
    wubumm_st_close(st);
    return 0;
}
