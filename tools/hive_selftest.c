#include <stdio.h>
#include "wubu_hive.h"

int main(void) {
    int h = wubu_hive_selftest();
    int a = wubu_arena_selftest();
    printf("HIVE  SELFTEST: %s\n", h ? "FAIL" : "PASS");
    printf("ARENA SELFTEST: %s\n", a ? "FAIL" : "PASS");
    if (h || a) { printf("%d failure(s)\n", h + a); return 1; }
    return 0;
}
