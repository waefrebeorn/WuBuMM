/* test_vocoder_verify.c — decode a latent with wubumm_vocoder (C) and dump
 * raw monoL/monoR float buffers. Compared in Python against the PyTorch
 * MiniMaxMusic3Vocoder reference (which takes the full 128-ch latent and
 * outputs [2, samples]). No WAV ambiguity. */
#include "wubumm_vocoder.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static void write_raw(const char *p, const float *d, size_t n) {
    FILE *f = fopen(p, "wb"); if (!f) { fprintf(stderr,"open %s\n",p); return; }
    fwrite(d, sizeof(float), n, f); fclose(f);
}
static void write_wav(const char *p, const float *mono, int n, int sr) {
    FILE *f = fopen(p,"wb"); if(!f) return;
    int dl = n*2; unsigned char H[44];
    memcpy(H,"RIFF",4); unsigned int c=36+dl; memcpy(H+4,&c,4); memcpy(H+8,"WAVE",4);
    memcpy(H+12,"fmt ",4); unsigned int sc=16; memcpy(H+16,&sc,4);
    unsigned short af=1,ch=1; memcpy(H+20,&af,2); memcpy(H+22,&ch,2);
    memcpy(H+24,&sr,4); unsigned int br=(unsigned)sr*2; memcpy(H+28,&br,4);
    unsigned short ba=2,bps=16; memcpy(H+32,&ba,2); memcpy(H+34,&bps,2);
    memcpy(H+36,"data",4); memcpy(H+40,&dl,4);
    fwrite(H,1,44,f);
    for(int i=0;i<n;i++){ float v=fmaxf(-1.f,fminf(1.f,mono[i])); short s=(short)(v*32767.f); fwrite(&s,1,2,f);} fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr,"usage: %s <vocdir> <latent.bin> <outdir>\n",argv[0]); return 1; }
    const char *vd = argv[1];
    const char *lp = argv[2];
    const char *od = argv[3];
    FILE *f = fopen(lp,"rb"); if(!f){fprintf(stderr,"open latent\n");return 1;}
    fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
    int nf = (int)(sz/4);
    float *lat = malloc(sz); fread(lat,1,sz,f); fclose(f);
    int IC=128, F = nf/IC;
    fprintf(stderr,"latent: %d floats -> %d ch x %d frames\n", nf, IC, F);

    wubumm_vocoder_t *v = wubumm_vocoder_create(vd, F*512+64);
    if(!v){fprintf(stderr,"vocoder create failed\n");free(lat);return 1;}

    int cap = F*512+64;
    float *mL = malloc(cap*sizeof(float)), *mR = malloc(cap*sizeof(float));
    int nL = wubumm_vocoder_decode(v, lat,            mL, F);
    int nR = wubumm_vocoder_decode(v, lat + (size_t)64*F, mR, F);
    fprintf(stderr,"decode L=%d R=%d\n", nL, nR);

    char pL[256], pR[256], pLw[256], pRw[256];
    snprintf(pL,sizeof(pL),"%s/c_monoL.bin",od);
    snprintf(pR,sizeof(pR),"%s/c_monoR.bin",od);
    snprintf(pLw,sizeof(pLw),"%s/c_monoL.wav",od);
    snprintf(pRw,sizeof(pRw),"%s/c_monoR.wav",od);
    write_raw(pL, mL, nL);
    write_raw(pR, mR, nR);
    write_wav(pLw, mL, nL, 44100);
    write_wav(pRw, mR, nR, 44100);
    fprintf(stderr,"wrote %s / %s + wav\n", pL, pR);
    free(mL); free(mR); free(lat); wubumm_vocoder_destroy(v);
    return 0;
}
