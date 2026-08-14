/* test_sampler.c — verify flow-matching Euler sampler correctness */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_sampler.h"

int main(void){
    printf("=== flow-matching Euler sampler test ===\n");
    /* 10 steps, no shift (Music3-like) */
    wubumm_sampler_t *s = wubumm_sampler_create(10, 1.0f);
    if (!s){ printf("FAIL create\n"); return 1; }
    int ns = wubumm_sampler_num_steps(s);
    printf("num_steps = %d\n", ns);
    /* Verify: first timestep ~1.0 (clean-ish), last ~0.0 (noise) */
    float t0 = wubumm_sampler_timestep(s, 0);
    float tN = wubumm_sampler_timestep(s, ns-1);
    printf("t[0]=%f (should be ~0.0=noise), t[last]=%f (should be ~1.0=clean)\n", t0, tN);
    if (t0 > 0.2f || tN < 0.8f){ printf("FAIL timestep range\n"); return 1; }
    /* Verify: sigma decreases */
    int ok = 1;
    for (int i = 1; i < ns; i++){
        if (wubumm_sampler_sigma(s,i) >= wubumm_sampler_sigma(s,i-1)) ok = 0;
    }
    if (!ok){ printf("FAIL sigma not decreasing\n"); return 1; }
    /* Test scale_noise: t=1 -> x_t = x0, t=0 -> x_t = noise */
    float x0[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float noise[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    float xt[4];
    wubumm_sampler_scale_noise(s, xt, x0, noise, 1.0f, 4);
    for (int i = 0; i < 4; i++) if (fabsf(xt[i]-x0[i])>1e-6f) ok = 0;
    if (!ok){ printf("FAIL scale_noise t=1\n"); return 1; }
    wubumm_sampler_scale_noise(s, xt, x0, noise, 0.0f, 4);
    for (int i = 0; i < 4; i++) if (fabsf(xt[i]-noise[i])>1e-6f) ok = 0;
    if (!ok){ printf("FAIL scale_noise t=0\n"); return 1; }
    /* Test Euler step: with v=0, x should not change (x0=x_t, r*x+(1-r)*x=x) */
    float xv[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    wubumm_sampler_step(s, xv, vv, 4, 0);
    for (int i = 0; i < 4; i++) if (fabsf(xv[i]-(float)(i+1))>1e-5f) ok = 0;
    if (!ok){ printf("FAIL euler step v=0\n"); return 1; }
    /* Test with shift=12 (H3 video) */
    wubumm_sampler_t *s12 = wubumm_sampler_create(50, 12.0f);
    if (!s12){ printf("FAIL create shift=12\n"); return 1; }
    printf("shift=12: num_steps=%d, t[0]=%f, t[last]=%f\n",
           wubumm_sampler_num_steps(s12),
           wubumm_sampler_timestep(s12,0),
           wubumm_sampler_timestep(s12,wubumm_sampler_num_steps(s12)-1));
    wubumm_sampler_destroy(s12);
    wubumm_sampler_destroy(s);
    printf("ALL PASSED\n");
    return 0;
}
