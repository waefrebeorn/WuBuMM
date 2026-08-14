/* test_h3model.c — verify H3 full model creation */
#include <stdio.h>
#include <stdlib.h>
#include "wubumm_h3model.h"

int main(void){
    printf("=== H3 full model test ===\n");
    wubumm_h3model_t *m = wubumm_h3model_init();
    if (!m){ printf("FAIL init\n"); return 1; }
    printf("H3 model created OK\n");
    wubumm_h3model_close(m);
    printf("ALL PASSED\n");
    return 0;
}
