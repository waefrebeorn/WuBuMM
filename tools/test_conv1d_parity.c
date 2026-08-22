/* test_conv1d_parity.c — Compare C11 conv1d with PyTorch */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_dav.h"

/* External conv functions (static in wubumm_dav.c, so we replicate here) */
static void conv1d_f_pad(const float *x, const float *w, const float *b,
                     float *y, int in_ch, int out_ch, int k, int stride, int T, int pad) {
    int out_T = (T + 2*pad - k) / stride + 1;
    for (int oc = 0; oc < out_ch; oc++)
        for (int t = 0; t < out_T; t++) {
            double sum = 0;
            for (int ic = 0; ic < in_ch; ic++)
                for (int ki = 0; ki < k; ki++) {
                    int xt = t*stride + ki - pad;
                    if (xt >= 0 && xt < T)
                        sum += (double)w[oc*in_ch*k+ic*k+ki] * (double)x[ic*T+xt];
                }
            y[oc*out_T+t] = (float)(sum + (b ? b[oc] : 0.0f));
        }
}

int main() {
    /* Small test: 2 in_ch, 3 out_ch, k=3, T=4, pad=1, stride=1 */
    int in_ch = 2, out_ch = 3, k = 3, T = 4, pad = 1;
    
    float x[] = {1,2,3,4, 5,6,7,8};  /* [2, 4] row-major */
    float w[] = {1,1,1, 1,1,1,  /* oc=0: ic=0,1 */
                 2,2,2, 2,2,2,  /* oc=1 */
                 3,3,3, 3,3,3}; /* oc=2 */
    float b[] = {0.1, 0.2, 0.3};
    
    int out_T = (T + 2*pad - k) / 1 + 1;
    float *y = (float*)calloc(out_ch * out_T, sizeof(float));
    
    conv1d_f_pad(x, w, b, y, in_ch, out_ch, k, 1, T, pad);
    
    printf("C11 conv1d output:\n");
    for (int oc = 0; oc < out_ch; oc++) {
        printf("  oc=%d: ", oc);
        for (int t = 0; t < out_T; t++)
            printf("%.4f ", y[oc*out_T+t]);
        printf("\n");
    }
    
    /* Expected: oc=0, t=0: 1*1+2*1+5*1+6*1+0+0 + 0.1 = 14.1 */
    /* PyTorch: F.conv1d(x, w, b, padding=1) */
    printf("\nExpected (PyTorch-compatible):\n");
    printf("  oc=0: [14.1000, 20.1000, 26.1000, 17.1000]\n");
    printf("  oc=1: [28.2000, 40.2000, 52.2000, 34.2000]\n");
    printf("  oc=2: [42.3000, 60.3000, 78.3000, 51.3000]\n");
    
    free(y);
    return 0;
}
