#include <stdio.h>
#include "wubu_hive.h"

int main(void) {
    int f = wubu_hive_selftest();
    if (f) { printf("HIVE SELFTEST: %d FAILURES\n", f); return 1; }
    printf("HIVE SELFTEST: PASS\n");
    return 0;
}
