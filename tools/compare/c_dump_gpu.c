/* c_dump_gpu.c — run the WuBuMM C11/GPU flow transformer for N layers and dump the
 * final [len, D] block output (raw F32) for cosine-similarity comparison.
 * Same structural prefix + time-token as the engine. Uses wubumm_flowmodel_forward
 * (GPU path). Build (MSYS):
 *   gcc -O2 -fopenmp -I src c_dump_gpu.c src/wubumm_flowmodel.c src/wubumm_flowmodel_gpu.c \
 *     src/wubumm_flowmodel_load.c src/wubumm_matmul.c src/wubumm_folded.c src/wubumm_nf4.c \
 *     src/wubumm_gpu.c src/wubumm_vk2.c src/wubumm_rmsnorm.c src/wubumm_fused.c \
 *     -lm -fopenmp -lvulkan-1 -o c_dump_gpu.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "wubumm_flowmodel.h"
#include "wubumm_gpu.h"

/* load fn is implemented in wubumm_flowmodel_load.c, not in a header */
extern wubumm_flowmodel_t *wubumm_flowmodel_load(const char *weight_dir, int max_len);

#define D 2048
#define IC 128
#define COND 2048

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s <weight_dir> <n_layers> <out_path> [seed]\n", argv[0]); return 1; }
    const char *wd = argv[1];
    int nl = atoi(argv[2]);
    const char *outp = argv[3];
    int seed = argc > 4 ? atoi(argv[4]) : 7;
    long L = 12, concat = 2*IC+COND, len = L+1;

    wubumm_flowmodel_t *m = wubumm_flowmodel_load(wd, (int)L);
    if (!m) { fprintf(stderr, "load fail\n"); return 1; }
    wubumm_gpu_t *g = wubumm_gpu_create();
    if (!wubumm_gpu_available(g)) { fprintf(stderr, "no gpu\n"); return 2; }
    wubumm_flowmodel_set_gpu(g);
    wubumm_flowmodel_gpu_upload_weights(m);
    wubumm_flowmodel_gpu_set_nlayers(nl);  /* run exactly nl layers */

    srand(seed);
    float *latent = malloc(L*IC*sizeof(float));
    float *cond   = malloc(L*COND*sizeof(float));
    if (argc > 5) {
        FILE *fl=fopen(argv[4],"rb"); FILE *fc=fopen(argv[5],"rb");
        if(fl && fc){ fread(latent,4,L*IC,fl); fread(cond,4,L*COND,fc); fclose(fl); fclose(fc); }
    } else {
        for (long i=0;i<L*IC;i++) latent[i]=((float)(rand()%2000-1000))/1000.0f;
        for (long i=0;i<L*COND;i++) cond[i]=((float)(rand()%2000-1000))/1000.0f;
    }

    /* The shared files are written by Python as [L,IC]/[L,COND] row-major, but
     * wubumm_flowmodel_forward expects channel-major [IC,L]/[COND,L]. Transpose
     * before the engine call — the old code fed the transpose straight in,
     * corrupting every latent row while leaving the time token intact. */
    float *lat_cm = latent, *cond_cm = cond;
    if (argc > 5) {
        lat_cm = malloc(L*IC*sizeof(float));
        cond_cm = malloc(L*COND*sizeof(float));
        for (long t=0;t<L;t++) for (long c=0;c<IC;c++) lat_cm[c*L+t] = latent[t*IC+c];
        for (long t=0;t<L;t++) for (long c=0;c<COND;c++) cond_cm[c*L+t] = cond[t*COND+c];
    }
    wubumm_flowmodel_forward(m, lat_cm, cond_cm, 0.5f);  /* timestep 0.5 */

    /* after forward, x holds [len,D] (post blocks, pre-postprocess). Dump it. */
    FILE *f = fopen(outp, "wb");
    fwrite(m->x, 4, len*D, f);
    fclose(f);
    printf("GPU_DUMP done: layers=%d len=%ld D=%d -> %s\n", nl, len, D, outp);
    return 0;
}
