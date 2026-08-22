/* tools/repro2_gpu.c — minimal 2-call GPU forward repro to catch the
 * "crashes on 2nd forward" bug. Installs a SIGSEGV/SIGABRT handler so we get
 * a real signal instead of a silent 127. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <setjmp.h>
#include <math.h>
#include "wubumm_flowmodel.h"
#include "wubumm_gpu.h"

static jmp_buf g_jb;
static void on_signal(int s) {
    const char *n = (s == 11) ? "SIGSEGV" : (s == 6) ? "SIGABRT" : "SIG??";
    fprintf(stderr, "\n>>> CAUGHT %s (signal %d) <<<\n", n, s);
    longjmp(g_jb, s);
}

int main(int argc, char **argv) {
    const char *wd = (argc > 1) ? argv[1] : "E:/WuBuMM/build/transformer_weights";
    int L = (argc > 2) ? atoi(argv[2]) : 16;
    signal(SIGSEGV, on_signal);
    signal(SIGABRT, on_signal);

    wubumm_flowmodel_t *flow = wubumm_flowmodel_load(wd, L + 1);
    if (!flow) { fprintf(stderr, "FAIL load\n"); return 1; }
    wubumm_gpu_t *gpu = wubumm_gpu_create();
    if (!wubumm_gpu_available(gpu)) { fprintf(stderr, "NO GPU\n"); return 2; }
    wubumm_flowmodel_set_gpu(gpu);
    if (wubumm_flowmodel_gpu_upload_weights(flow) != 0) { fprintf(stderr, "FAIL upload\n"); return 1; }
    wubumm_flowmodel_set_gpu(gpu);

    int IC = 128, COND = 2048;
    float *lat = (float*)malloc((size_t)IC * L * sizeof(float));
    float *cond = (float*)malloc((size_t)COND * L * sizeof(float));
    srand(42);
    for (int i = 0; i < IC*L; i++) lat[i] = ((float)(rand()%2000-1000))/1000.0f;
    for (int i = 0; i < COND*L; i++) cond[i] = ((float)(rand()%2000-1000))/5000.0f;

    for (int call = 0; call < 3; call++) {
        fprintf(stderr, "--- forward call %d ---\n", call);
        if (setjmp(g_jb)) {
            fprintf(stderr, ">>> crash during forward call %d <<<\n", call);
            return 3;
        }
        wubumm_flowmodel_forward(flow, lat, cond, 0.5f);
        float s = 0; for (int i = 0; i < IC*L; i++) s += lat[i]*lat[i];
        fprintf(stderr, "call %d OK, latent rms=%.4f\n", call, sqrtf(s/(IC*L)));
        for (int i = 0; i < IC*L; i++) lat[i] *= 0.7f;
    }
    fprintf(stderr, "ALL 3 CALLS OK\n");
    free(lat); free(cond);
    wubumm_gpu_destroy(gpu);
    wubumm_flowmodel_close(flow);
    return 0;
}
