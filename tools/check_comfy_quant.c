/* check_comfy_quant.c — prove the ConvRot option is READ, not inferred.
 *
 * Two-sided gate:
 *   A checkpoint whose comfy_quant blobs are corrupt non-JSON (the H3 INT8 ablation) must report
 *   convrot = 0.  Un-rotating those weights is what took the model to cos 0.59.
 *   A genuine Comfy-Org int8_convrot checkpoint must report convrot = 1, or real rotated models
 *   would silently decode as plain INT8.
 *
 * Only the header and the tiny blobs are touched, so this opens a 63 GB file without reading it.
 *
 * Build: see bt_cq.bat. Usage: check_comfy_quant.exe <ckpt.safetensors> [layer]
 */
#include <stdio.h>
#include <string.h>
#include "wubumm_safetensors.h"

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <ckpt.safetensors> [layer-prefix]\n", argv[0]);
        return 2;
    }
    const char *layer = (argc > 2) ? argv[2] : "blocks.0.attn.qkv_proj";
    wubumm_st_t *st = wubumm_st_open(argv[1]);
    if (!st) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }

    const int cq = wubumm_st_comfy_quant_flag(st, layer, "convrot");
    const int gs_present = wubumm_st_comfy_quant_flag(st, layer, "convrot_groupsize");

    char name[320];
    snprintf(name, sizeof(name), "%s.comfy_quant", layer);
    const st_tensor_info_t *ti = wubumm_st_find(st, name);

    printf("ckpt        : %s\n", argv[1]);
    printf("layer       : %s\n", layer);
    printf("marker      : %s\n", ti ? "present" : "absent");
    if (ti) printf("marker size : %lld bytes\n", (long long)ti->size);
    printf("convrot     : %d   <- %s\n", cq,
           cq ? "un-rotate weights after dequant" : "plain INT8, no un-rotation");
    printf("groupsize?  : %d\n", gs_present);
    wubumm_st_close(st);
    return 0;
}
