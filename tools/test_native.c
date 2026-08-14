/*
 * test_native.c — WuBuMM native kernel verification harness.
 * C11, self-contained, machine-parseable "N/N tests passed".
 * Run: ./build/test_native.exe   (via bash build_c11.sh test)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include "wubumm_nf4.h"
#include "wubumm_h3norm.h"
#include "wubumm_mmrope.h"
#include "wubumm_patchembed.h"
#include "wubumm_matmul.h"
#include "wubumm_rmsnorm.h"
#include "wubumm_folded.h"
#include "wubumm_gqa.h"
#include "wubumm_qwen3.h"
#include "wubumm_flowblock.h"

static int tests = 0, passed = 0;
#define CHECK(cond, name) do { \
    tests++; \
    if (cond) { passed++; printf("  [PASS] %s\n", name); } \
    else      { printf("  [FAIL] %s\n", name); } \
} while (0)
#define NEAR(a,b,tol) (fabsf((a)-(b)) <= (tol))

static void test_nf4(void) {
    printf("== NF4 dequant ==\n");
    /* Code 0 = -2.716777, code 15 = -0.034988. scale=1.0 */
    unsigned char packed = 0xF0; /* high nibble=15, low nibble=0 */
    float out[2];
    wubumm_nf4_dequantize_row(&packed, out, 1.0f, 2);
    CHECK(NEAR(out[0], -0.034988f, 1e-4f), "nf4 hi nibble=15 -> -0.034988");
    CHECK(NEAR(out[1], -2.716777f, 1e-4f), "nf4 lo nibble=0 -> -2.716777");
    CHECK(wubumm_nf4_row_bytes(1)==1 && wubumm_nf4_row_bytes(2)==1, "row_bytes ceil(n/2)");
    /* scale multiply */
    unsigned char c = 0x00;
    float o;
    wubumm_nf4_dequantize_row(&c, &o, 2.0f, 1);
    CHECK(NEAR(o, -2.716777f*2.0f, 1e-4f), "nf4 scale applied");
}

static void test_h3norm(void) {
    printf("== H3 hyperbolic norm ==\n");
    /* x=[1,0,0]; identity-ish W gate & up; verify SiLU+tanh formula. */
    float x[3] = {1.0f, 0.0f, 0.0f};
    float gate_w[3] = {1.0f, 0.0f, 0.0f};  /* out_dim=1, in_dim=3 */
    float up_w[3]   = {2.0f, 0.0f, 0.0f};
    float out[1];
    wubumm_h3norm_t *h = wubumm_h3norm_init(gate_w, NULL, up_w, NULL, 3, 1);
    CHECK(h != NULL, "h3norm F32 init");
    if (h) {
        wubumm_h3norm_apply(h, x, out);
        /* gate = SiLU(1) = 1*sigmoid(1), up = tanh(2) */
        float sig = 1.0f/(1.0f+expf(-1.0f));
        float silu = 1.0f*sig;
        float expected = silu * tanhf(2.0f);
        CHECK(NEAR(out[0], expected, 1e-4f), "h3norm SiLU(gate)*tanh(up) F32");
        /* Prove tanhf fix: tanf(2.0)=2.185 vs tanhf(2.0)=0.964. If the
         * old tanf bug were present, out would be silu*2.185. */
        float wrong = silu * tanf(2.0f);
        CHECK(fabsf(out[0]-wrong) > 1e-3f, "h3norm uses tanhf not tanf (bug fix)");
        wubumm_h3norm_close(h);
    }
    /* NF4 path: same weight values via codes. NF4 code 8 = -0.795728 (negative).
     * To get a POSITIVE weight W from a negative level, scale must be negative:
     *   W_gate = level * scale = (-0.7957) * sc = +1.0  -> sc = -1.0/0.7957
     *   W_up   = level * scale = (-0.7957) * sc2 = +2.0 -> sc2 = -2.0/0.7957 */
    float sc  = -1.0f/0.795728f;
    float sc2 = -2.0f/0.795728f;
    unsigned char eight = (unsigned char)(8<<4); /* hi nibble=8 -> level -0.795728 */
    float x2[3] = {1.0f, 0.0f, 0.0f};
    float o2[1];
    wubumm_h3norm_t *hn = wubumm_h3norm_init_nf4(&eight, sc, &eight, sc2, 3, 1);
    CHECK(hn != NULL, "h3norm NF4 init");
    if (hn) {
        wubumm_h3norm_apply(hn, x2, o2);
        float sig = 1.0f/(1.0f+expf(-1.0f));
        float expected = sig * tanhf(2.0f);
        CHECK(NEAR(o2[0], expected, 1e-3f), "h3norm NF4 matches F32 reference");
        wubumm_h3norm_close(hn);
    }
}

static void test_mmrope(void) {
    printf("== 3D MM-RoPE ==\n");
    /* pos=0 -> cos=1,sin=0 -> identity. head_dim=6 (3 segments of 2). */
    int pos[1] = {0};
    wubumm_mmrope_t *r = wubumm_mmrope_init(6, 10000.0f, 10000.0f, 10000.0f, 1,1,1, pos,pos,pos);
    CHECK(r != NULL, "mmrope init head_dim=6");
    float qk[6] = {1,2,3,4,5,6};
    float orig[6]; memcpy(orig, qk, sizeof qk);
    if (r) {
        wubumm_mmrope_apply(r, qk, 1, 1);
        int same = 1;
        for (int i=0;i<6;i++) if (fabsf(qk[i]-orig[i])>1e-4f) same=0;
        CHECK(same, "mmrope pos=0 is identity");
        wubumm_mmrope_close(r);
    }
    /* Nonzero pos changes values (no NaN). */
    int pos2[1] = {5};
    wubumm_mmrope_t *r2 = wubumm_mmrope_init(6, 10000.0f, 10000.0f, 10000.0f, 1,1,1, pos2,pos2,pos2);
    float qk2[6] = {1,2,3,4,5,6};
    if (r2) {
        wubumm_mmrope_apply(r2, qk2, 1, 1);
        int finite = 1;
        for (int i=0;i<6;i++) if (!isfinite(qk2[i])) finite=0;
        int changed = 0;
        for (int i=0;i<6;i++) if (fabsf(qk2[i]-orig[i])>1e-4f) changed=1;
        CHECK(finite && changed, "mmrope pos=5 finite + rotates");
        wubumm_mmrope_close(r2);
    }
    /* head_dim not divisible by 3 rejected */
    CHECK(wubumm_mmrope_init(4,1,1,1,1,1,1,pos,pos,pos)==NULL, "mmrope rejects head_dim%3");
}

static void test_patchembed(void) {
    printf("== ViT patch embed ==\n");
    /* 4x4 image, patch=2 -> 4 patches of 2x2. ch=1, hidden=2. */
    int ps=2, ch=1, hid=2, isz=4;
    float proj_w[2][4] = {{1,0,0,0}, {0,1,0,0}}; /* hid=2 x pfd=4 */
    wubumm_patchembed_t *p = wubumm_patchembed_init(ps, ch, hid, isz,
                                                    (const float*)proj_w, NULL, NULL);
    CHECK(p != NULL, "patchembed init");
    CHECK(wubumm_patchembed_num_patches(p) == 4, "4 patches for 4x4/2x2");
    float img[16];
    for (int i=0;i<16;i++) img[i]=(float)i; /* 0..15 row-major */
    float out[4][2];
    int np = wubumm_patchembed_forward(p, img, (float*)out);
    CHECK(np == 4, "patchembed forward returns 4");
    /* patch(0,0) = rows0-1,cols0-1 = {0,1,4,5}; proj -> [0,1] (row0 = first elt, row1 = second elt) */
    CHECK(NEAR(out[0][0], 0.0f, 1e-4f) && NEAR(out[0][1], 1.0f, 1e-4f), "patch(0,0) proj");
    /* patch(1,1) = rows2-3,cols2-3 = {10,11,14,15}; proj->[10,11] */
    CHECK(NEAR(out[3][0], 10.0f, 1e-4f) && NEAR(out[3][1], 11.0f, 1e-4f), "patch(3,3) proj");
    wubumm_patchembed_close(p);
    /* grid path equivalence */
    p = wubumm_patchembed_init(ps, ch, hid, isz, (const float*)proj_w, NULL, NULL);
    float patches[4][4] = {{0,1,4,5},{2,3,6,7},{8,9,12,13},{10,11,14,15}};
    float gout[4][2];
    wubumm_patchembed_forward_grid(p, (const float*)patches, (float*)gout);
    CHECK(NEAR(gout[0][0],0,1e-4f)&&NEAR(gout[0][1],1,1e-4f), "grid patch0 == full patch0");
    CHECK(NEAR(gout[3][0],10,1e-4f)&&NEAR(gout[3][1],11,1e-4f), "grid patch3 == full patch3");
    wubumm_patchembed_close(p);
}

static void test_matmul(void) {
    printf("== AVX2/F32 matmul ==\n");
    /* W = [[1,2],[3,4]], x = [5,6] -> y = [17, 39] */
    float W[4] = {1,2,3,4};
    float x[2] = {5,6};
    float y[2];
    wubumm_gemv_f32(W, x, y, 2, 2);
    CHECK(NEAR(y[0], 17.0f, 1e-4f) && NEAR(y[1], 39.0f, 1e-4f), "gemv_f32 basic");
    /* bias */
    float b[2] = {1, -1};
    wubumm_gemv_f32_bias(W, x, b, y, 2, 2);
    CHECK(NEAR(y[0], 18.0f, 1e-4f) && NEAR(y[1], 38.0f, 1e-4f), "gemv_f32 bias");
    /* AVX2 tail handling: K=10 (2 AVX2 + 2 tail) */
    float W2[20], x2[10];
    for (int i=0;i<10;i++) x2[i]=(float)(i+1);
    for (int m=0;m<2;m++) for (int k=0;k<10;k++) W2[m*10+k]=(float)(k+1+m);
    wubumm_gemv_f32(W2, x2, y, 2, 10);
    /* row0: sum k=1..10 of (k)*k... wait W2 row0 = [1..10], x=[1..10] */
    float exp0=0, exp1=0;
    for (int k=0;k<10;k++){ exp0 += (k+1)*(k+1); exp1 += (k+2)*(k+1); }
    CHECK(NEAR(y[0], exp0, 1e-3f) && NEAR(y[1], exp1, 1e-3f), "gemv_f32 K=10 tail");
    /* NF4 matmul: pack W as NF4 and compare to F32 */
    /* Use code 8 = -0.7957; choose scale so level*scale = 2.0 -> scale=-2.0/0.7957 */
    float sc = -2.0f/0.795728f;
    unsigned char packed[2] = {(unsigned char)(8<<4 | 8), (unsigned char)(8<<4 | 8)}; /* 4 codes = 2.0 each */
    /* W_expected (2 rows x 2 cols) = [[2,2],[2,2]]; x=[1,3] -> y=[8,8] */
    float x3[2] = {1,3};
    float y3[2];
    wubumm_gemv_nf4(packed, sc, x3, y3, 2, 2);
    CHECK(NEAR(y3[0], 8.0f, 1e-3f) && NEAR(y3[1], 8.0f, 1e-3f), "gemv_nf4 == F32");
    /* BF16 gemv: convert W to BF16, verify result close to F32 reference. */
    float Wb[4] = {1.5f, -2.25f, 0.5f, 3.0f};   /* 2x2 */
    uint16_t Wb16[4];
    wubumm_f32_to_bf16(Wb, Wb16, 4);
    float yb[2];
    wubumm_gemv_bf16(Wb16, x, yb, 2, 2);       /* x=[5,6] */
    /* F32 ref: [1.5*5-2.25*6, 0.5*5+3*6] = [-6, 20.5] (approx, bf16-rounded) */
    CHECK(NEAR(yb[0], -6.0f, 0.1f) && NEAR(yb[1], 20.5f, 0.1f), "gemv_bf16 ~ F32 ref");
    /* verify vs a bf16-rounding-aware scalar */
    wubumm_gemv_bf16(Wb16, x, yb, 2, 2);
    float w0r = 1.5f, w1r = -2.25f, w2r = 0.5f, w3r = 3.0f;
    CHECK(NEAR(yb[0], w0r*5 + w1r*6, 0.05f) && NEAR(yb[1], w2r*5 + w3r*6, 0.05f),
          "gemv_bf16 tail path (K=2<8)");
    /* MT version == single-thread version */
    float ymt[2];
    wubumm_gemv_bf16_mt(Wb16, x, ymt, 2, 2);
    CHECK(NEAR(ymt[0], yb[0], 1e-5f) && NEAR(ymt[1], yb[1], 1e-5f), "gemv_bf16_mt == single");
}

static void test_rmsnorm(void) {
    printf("== RMSNorm ==\n");
    /* x = [3,4], mean_sq=(9+16)/2=12.5, rms=3.5355, inv=0.2828
       x/sqrt(12.5+eps) = [0.8485, 1.1314]. */
    float x[2] = {3.0f, 4.0f};
    wubumm_rmsnorm(x, NULL, 2, 1e-5f);
    CHECK(NEAR(x[0], 3.0f/3.5355f, 1e-3f) && NEAR(x[1], 4.0f/3.5355f, 1e-3f), "rmsnorm basic");
    /* with weight w=[1,1] == identity (same result) */
    float y[2] = {3.0f, 4.0f};
    float w[2] = {1.0f, 1.0f};
    wubumm_rmsnorm(y, w, 2, 1e-5f);
    CHECK(NEAR(y[0], x[0], 1e-4f) && NEAR(y[1], x[1], 1e-4f), "rmsnorm w=[1,1] identity");
    /* non-identity weight scales output */
    float z[2] = {3.0f, 4.0f};
    float w2[2] = {2.0f, 2.0f};
    wubumm_rmsnorm(z, w2, 2, 1e-5f);
    CHECK(NEAR(z[0], x[0]*2.0f, 1e-4f), "rmsnorm weight scales");
    /* tail (non-multiple of 8) */
    float t[10];
    float tw[10];
    for (int i=0;i<10;i++){ t[i]=(float)(i+1); tw[i]=1.0f; }
    wubumm_rmsnorm(t, tw, 10, 1e-5f);
    float ss=0; for(int i=0;i<10;i++) ss += (float)((i+1)*(i+1));
    float inv = 1.0f/sqrtf(ss/10.0f + 1e-5f);
    CHECK(NEAR(t[0], 1.0f*inv, 1e-4f) && NEAR(t[9], 10.0f*inv, 1e-4f), "rmsnorm K=10 tail");
    /* batch */
    float b[4] = {3,4,6,8};
    float bw[2] = {1,1};
    wubumm_rmsnorm_batch(b, bw, 2, 2, 1e-5f);
    CHECK(NEAR(b[0], 3.0f/3.5355f, 1e-3f) && NEAR(b[2], 6.0f/7.0710f, 1e-3f), "rmsnorm batch");
}

static void test_folded(void) {
    printf("== Folded sin/cos/exp ==\n");
    /* Compare folded vs libm across the circle. */
    double worst_sin = 0, worst_cos = 0, worst_exp = 0;
    for (int i = -628; i <= 628; i += 7) {
        float x = (float)i / 100.0f;
        float fs = wubumm_sin_folded(x);
        float fc = wubumm_cos_folded(x);
        float ds = fabsf(fs - sinf(x));
        float dc = fabsf(fc - cosf(x));
        if (ds > worst_sin) worst_sin = ds;
        if (dc > worst_cos) worst_cos = dc;
        /* exp: check RELATIVE error (exp grows huge; abs is the wrong metric).
         * For SiLU/softmax, relative accuracy is what matters. */
        if (x > -5.0f && x < 5.0f) {
            float fe = wubumm_exp_folded(x);
            float rel = fabsf(fe - expf(x)) / expf(x);
            if (rel > worst_exp) worst_exp = rel;
        }
    }
    CHECK(worst_sin < 1e-5f, "folded sin within 1e-5 of libm");
    CHECK(worst_cos < 1e-5f, "folded cos within 1e-5 of libm");
    CHECK(worst_exp < 1e-3f, "folded exp rel err < 1e-3 of libm");
    /* sin²+cos² = 1 (normalization identity) */
    float s = wubumm_sin_folded(1.234f);
    float c = wubumm_cos_folded(1.234f);
    CHECK(NEAR(s*s + c*c, 1.0f, 1e-6f), "sin²+cos²=1 normalized");
    /* exact special values */
    CHECK(NEAR(wubumm_sin_folded(0.0f), 0.0f, 1e-6f), "sin(0)=0");
    CHECK(NEAR(wubumm_cos_folded(0.0f), 1.0f, 1e-6f), "cos(0)=1");
    CHECK(NEAR(wubumm_sin_folded((float)M_PI/2), 1.0f, 1e-5f), "sin(pi/2)=1");
    CHECK(NEAR(wubumm_cos_folded((float)M_PI), -1.0f, 1e-5f), "cos(pi)=-1");
    /* SiLU */
    CHECK(NEAR(wubumm_silu_folded(0.0f), 0.0f, 1e-6f), "silu(0)=0");
    float silu_ref = 1.0f/(1.0f+expf(-1.0f));
    CHECK(NEAR(wubumm_silu_folded(1.0f), silu_ref, 1e-4f), "silu(1)=sigmoid(1)");
}

static void test_gqa(void) {
    printf("== GQA decode ==\n");
    /* n_q=2, n_kv=1, head_dim=4, max_ctx=4. Both query heads share KV head 0. */
    const int NQ=2, NKV=1, HD=4, MC=4;
    float kc[NKV*MC*HD], vc[NKV*MC*HD];
    memset(kc,0,sizeof kc); memset(vc,0,sizeof vc);
    wubumm_gqa_t *g = wubumm_gqa_init(NQ, NKV, HD, 1.0f, MC, kc, vc);
    CHECK(g != NULL, "gqa init");
    /* Cache one KV at pos 0: k=[1,0,0,0], v=[5,6,7,8]. */
    float k0[4]={1,0,0,0}, v0[4]={5,6,7,8};
    wubumm_gqa_cache_kv(g, 0, 0, k0, v0);
    /* q identical to k -> score=1 -> softmax=1 -> out = v. */
    float q[2][4] = {{1,0,0,0},{1,0,0,0}};
    float out[2][4];
    wubumm_gqa_decode(g, (const float*)q, 1, (float*)out);
    CHECK(NEAR(out[0][0],5,1e-4f)&&NEAR(out[0][3],8,1e-4f), "gqa single KV -> out=V");
    CHECK(NEAR(out[1][0],5,1e-4f)&&NEAR(out[1][3],8,1e-4f), "gqa grouped head2 shares KV");
    /* Two KVs: cache pos1 k=[0,1,0,0] v=[1,2,3,4]. q=[0.7,0.7,0,0] close to both */
    float k1[4]={0,1,0,0}, v1[4]={1,2,3,4};
    wubumm_gqa_cache_kv(g, 0, 1, k1, v1);
    /* q exactly k0 over 2 KVs: scores=[1,0], softmax=[e/(e+1), 1/(e+1)]
       = [0.731, 0.269] -> out = 0.731*v0 + 0.269*v1 (a blend, NOT full conc) */
    float q2[2][4] = {{1,0,0,0},{1,0,0,0}};
    float out2[2][4];
    wubumm_gqa_decode(g, (const float*)q2, 2, (float*)out2);
    float w0 = expf(1.0f)/(expf(1.0f)+1.0f), w1 = 1.0f/(expf(1.0f)+1.0f);
    float e0 = w0*5.0f + w1*1.0f;   /* v0[0]=5, v1[0]=1 */
    float e3 = w0*8.0f + w1*4.0f;   /* v0[3]=8, v1[3]=4 */
    CHECK(NEAR(out2[0][0], e0, 1e-4f) && NEAR(out2[0][3], e3, 1e-4f), "gqa 2-KV softmax blend (pos0-strong)");
    /* q exactly k1: scores=[0,1], softmax=[1/(e+1), e/(e+1)] -> weighted toward v1 */
    float q3[2][4] = {{0,1,0,0},{0,1,0,0}};
    float out3[2][4];
    wubumm_gqa_decode(g, (const float*)q3, 2, (float*)out3);
    float e1_0 = w1*5.0f + w0*1.0f;
    float e1_3 = w1*8.0f + w0*4.0f;
    CHECK(NEAR(out3[0][0], e1_0, 1e-4f) && NEAR(out3[0][3], e1_3, 1e-4f), "gqa 2-KV softmax blend (pos1-strong)");
    wubumm_gqa_close(g);
    /* GQA invariant: n_q % n_kv must be 0 */
    float dummy[16];
    CHECK(wubumm_gqa_init(3,2,4,1.0f,4,dummy,dummy)==NULL, "gqa rejects n_q%n_kv");
}

static void test_qwen3(void) {
    printf("== Qwen3 block ==\n");
    /* Tiny synthetic config: H=8, q=2 heads, kv=1, hd=4, ffn=8. */
    const int H=8, QH=2, KVH=1, HD=4, FF=8, MC=4;
    float kc[KVH*MC*HD], vc[KVH*MC*HD];
    memset(kc,0,sizeof kc); memset(vc,0,sizeof vc);
    /* Identity-ish weights. wq: hidden->q_heads*hd. Build diag-ish. */
    float wq[QH*HD*H], wk[KVH*HD*H], wv[KVH*HD*H], wo[H*QH*HD];
    float fw1[FF*H], fw3[FF*H], fw2[H*FF];
    float n1[H], n2[H];
    memset(wq,0,sizeof wq); memset(wk,0,sizeof wk); memset(wv,0,sizeof wv);
    memset(wo,0,sizeof wo); memset(fw1,0,sizeof fw1); memset(fw3,0,sizeof fw3);
    memset(fw2,0,sizeof fw2);
    for (int i=0;i<H;i++){ n1[i]=1.0f; n2[i]=1.0f; }
    /* q proj picks first 4 dims; k/v pick next 4 */
    for (int h=0; h<QH; h++) for (int d=0; d<HD; d++) wq[(h*HD+d)*H + (h*HD+d)] = 1.0f;
    for (int d=0; d<HD; d++) { wk[d*H + d] = 1.0f; wv[d*H + d] = 1.0f; }
    /* wo: identity */
    for (int h=0; h<QH; h++) for (int d=0; d<HD; d++) wo[(h*HD+d)*H + (h*HD+d)] = 1.0f;
    /* FFN: w1 picks even idx, w3 odd idx, w2 sums -> x += x */
    for (int f=0; f<FF; f++){ fw1[f*H + (f%H)] = 1.0f; fw3[f*H + ((f+1)%H)] = 1.0f; }
    for (int i=0;i<H;i++) for (int f=0; f<FF; f++) fw2[i*FF + f] = (f%H==i)?1.0f:0.0f;

    wubumm_qwen3_t *b = wubumm_qwen3_init(H, QH, KVH, HD, FF, MC, wq,wk,wv,wo, fw1,fw3,fw2, n1,n2, kc,vc);
    CHECK(b != NULL, "qwen3 init");
    float x[H];
    for (int i=0;i<H;i++) x[i]=(float)(i+1);   /* 1..8 */
    /* first step: no prior context, pos0 */
    wubumm_qwen3_forward(b, x, 0);
    int finite=1, nonzero=0;
    for (int i=0;i<H;i++){ if(!isfinite(x[i])) finite=0; if(x[i]!=0) nonzero=1; }
    CHECK(finite, "qwen3 fwd pos0 finite");
    CHECK(nonzero, "qwen3 fwd pos0 non-zero output");
    /* second step: with cached context */
    for (int i=0;i<H;i++) x[i]=(float)(i+1);
    wubumm_qwen3_forward(b, x, 1);
    finite=1; for (int i=0;i<H;i++) if(!isfinite(x[i])) finite=0;
    CHECK(finite, "qwen3 fwd pos1 (with KV ctx) finite");
    wubumm_qwen3_close(b);

    /* BF16 path: convert the same weights to BF16, verify close to F32 result. */
    float xf[H];
    for (int i=0;i<H;i++) xf[i]=(float)(i+1);
    /* fresh caches for the F32 reference (don't reuse the polluted kc/vc) */
    float kf[KVH*MC*HD], vf[KVH*MC*HD];
    memset(kf,0,sizeof kf); memset(vf,0,sizeof vf);
    wubumm_qwen3_t *b2 = wubumm_qwen3_init(H, QH, KVH, HD, FF, MC, wq,wk,wv,wo, fw1,fw3,fw2, n1,n2, kf,vf);
    wubumm_qwen3_forward(b2, xf, 0);
    /* BF16 weights */
    uint16_t wq16[QH*HD*H], wk16[KVH*HD*H], wv16[KVH*HD*H], wo16[H*QH*HD];
    uint16_t fw116[FF*H], fw316[FF*H], fw216[H*FF], n116[H], n216[H];
    wubumm_f32_to_bf16(wq, wq16, QH*HD*H);
    wubumm_f32_to_bf16(wk, wk16, KVH*HD*H);
    wubumm_f32_to_bf16(wv, wv16, KVH*HD*H);
    wubumm_f32_to_bf16(wo, wo16, H*QH*HD);
    wubumm_f32_to_bf16(fw1, fw116, FF*H);
    wubumm_f32_to_bf16(fw3, fw316, FF*H);
    wubumm_f32_to_bf16(fw2, fw216, H*FF);
    wubumm_f32_to_bf16(n1, n116, H);
    wubumm_f32_to_bf16(n2, n216, H);
    float kb[KVH*MC*HD], vb[KVH*MC*HD];
    memset(kb,0,sizeof kb); memset(vb,0,sizeof vb);
    wubumm_qwen3_t *bb = wubumm_qwen3_init_bf16(H, QH, KVH, HD, FF, MC, wq16,wk16,wv16,wo16,
        fw116,fw316,fw216, n116,n216, kb, vb);
    CHECK(bb != NULL, "qwen3 BF16 init");
    float xb[H];
    for (int i=0;i<H;i++) xb[i]=(float)(i+1);
    wubumm_qwen3_forward(bb, xb, 0);
    /* compare BF16 vs F32 output (tolerate BF16 quantization error) */
    float maxd=0;
    for (int i=0;i<H;i++){ float d=fabsf(xb[i]-xf[i]); if(d>maxd)maxd=d; }
    if (maxd >= 0.5f) {
        printf("  [info] BF16 maxdiff=%.4f\n", maxd);
        printf("  [info] F32:  "); for (int i=0;i<H;i++) printf("%.3f ", xf[i]); printf("\n");
        printf("  [info] BF16: "); for (int i=0;i<H;i++) printf("%.3f ", xb[i]); printf("\n");
    }
    CHECK(maxd < 0.5f, "qwen3 BF16 output close to F32 (maxdiff<0.5)");
    int bfinite=1; for (int i=0;i<H;i++) if(!isfinite(xb[i])) bfinite=0;
    CHECK(bfinite, "qwen3 BF16 fwd finite");
    wubumm_qwen3_close(b2);
    wubumm_qwen3_close(bb);
}

static void test_flowblock(void) {
    printf("== Flow-matching block ==\n");
    /* tiny: d=16, inner=8, heads=2, kv=1, hd=8, maxctx=4 */
    const int D=16, INNER=8, NH=2, KV=1, HD=8, MC=4;
    float kc[KV*MC*HD], vc[KV*MC*HD];
    memset(kc,0,sizeof kc); memset(vc,0,sizeof vc);
    float to_q[NH*HD*D], to_k[KV*HD*D], to_v[KV*HD*D], to_out[D*NH*HD];
    float ff_in[2*INNER*D], ff_out[D*INNER];
    float n1w[D], n1b[D], n2w[D], n2b[D];
    float fib[2*INNER], fob[D];   /* FFN biases */
    memset(to_q,0,sizeof to_q); memset(to_k,0,sizeof to_k); memset(to_v,0,sizeof to_v);
    memset(to_out,0,sizeof to_out); memset(ff_in,0,sizeof ff_in); memset(ff_out,0,sizeof ff_out);
    for (int i=0;i<D;i++){ n1w[i]=1.0f; n1b[i]=0.0f; n2w[i]=1.0f; n2b[i]=0.0f; fib[i]=0.0f; fib[INNER+i]=0.0f; fob[i]=0.0f; }
    /* identity-ish projections */
    for (int h=0;h<NH;h++) for (int d=0;d<HD;d++) to_q[(h*HD+d)*D + (h*HD+d)] = 1.0f;
    for (int d=0;d<HD;d++){ to_k[d*D+d]=1.0f; to_v[d*D+d]=1.0f; }
    for (int h=0;h<NH;h++) for (int d=0;d<HD;d++) to_out[(h*HD+d)*D + (h*HD+d)] = 1.0f;
    /* ff_in first INNER rows gate=identity pick, up=pick shifted; ff_out sums */
    for (int f=0;f<INNER;f++){ ff_in[f*D + (f%D)] = 1.0f; ff_in[(INNER+f)*D + ((f+1)%D)] = 1.0f; }
    for (int i=0;i<D;i++) for (int f=0;f<INNER;f++) ff_out[i*INNER+f] = (f%D==i)?1.0f:0.0f;

    wubumm_flowblock_t *b = wubumm_flowblock_init(D, INNER, NH, KV, HD, 8, MC,
        to_q,to_k,to_v,to_out, ff_in,ff_out, fib,fob, n1w,n1b,n2w,n2b, kc,vc);
    CHECK(b != NULL, "flowblock init");
    float x[D]; for (int i=0;i<D;i++) x[i]=(float)(i+1);
    float t[D]; for (int i=0;i<D;i++) t[i]=0.01f;
    wubumm_flowblock_forward(b, x, t, D, 0);
    int finite=1, nz=0;
    for (int i=0;i<D;i++){ if(!isfinite(x[i])) finite=0; if(x[i]!=0) nz++; }
    CHECK(finite, "flowblock fwd finite");
    CHECK(nz > 0, "flowblock fwd non-zero output");
    /* second step with ctx */
    for (int i=0;i<D;i++) x[i]=(float)(i+1);
    wubumm_flowblock_forward(b, x, t, D, 1);
    finite=1; for (int i=0;i<D;i++) if(!isfinite(x[i])) finite=0;
    CHECK(finite, "flowblock fwd pos1 (KV ctx) finite");
    wubumm_flowblock_close(b);

    /* BF16 path matches F32 */
    uint16_t q16[NH*HD*D],k16[KV*HD*D],v16[KV*HD*D],o16[D*NH*HD],fi16[2*INNER*D],fo16[D*INNER];
    uint16_t n1w16[D],n1b16[D],n2w16[D],n2b16[D],fib16[2*INNER],fob16[D];
    wubumm_f32_to_bf16(to_q,q16,NH*HD*D); wubumm_f32_to_bf16(to_k,k16,KV*HD*D);
    wubumm_f32_to_bf16(to_v,v16,KV*HD*D); wubumm_f32_to_bf16(to_out,o16,D*NH*HD);
    wubumm_f32_to_bf16(ff_in,fi16,2*INNER*D); wubumm_f32_to_bf16(ff_out,fo16,D*INNER);
    wubumm_f32_to_bf16(n1w,n1w16,D); wubumm_f32_to_bf16(n1b,n1b16,D);
    wubumm_f32_to_bf16(n2w,n2w16,D); wubumm_f32_to_bf16(n2b,n2b16,D);
    wubumm_f32_to_bf16(fib,fib16,2*INNER); wubumm_f32_to_bf16(fob,fob16,D);
    float kbf[KV*MC*HD], vbf[KV*MC*HD]; memset(kbf,0,sizeof kbf); memset(vbf,0,sizeof vbf);
    wubumm_flowblock_t *bb = wubumm_flowblock_init_bf16(D, INNER, NH, KV, HD, 8, MC,
        q16,k16,v16,o16, fi16,fo16, fib16,fob16, n1w16,n1b16,n2w16,n2b16, kbf,vbf);
    CHECK(bb != NULL, "flowblock BF16 init");
    float xb[D]; for (int i=0;i<D;i++) xb[i]=(float)(i+1);
    wubumm_flowblock_forward(bb, xb, t, D, 0);
    /* reference F32 output */
    float xf[D]; for (int i=0;i<D;i++) xf[i]=(float)(i+1);
    float kf2[KV*MC*HD], vf2[KV*MC*HD]; memset(kf2,0,sizeof kf2); memset(vf2,0,sizeof vf2);
    wubumm_flowblock_t *b2 = wubumm_flowblock_init(D, INNER, NH, KV, HD, 8, MC,
        to_q,to_k,to_v,to_out, ff_in,ff_out, fib,fob, n1w,n1b,n2w,n2b, kf2,vf2);
    wubumm_flowblock_forward(b2, xf, t, D, 0);
    float maxd=0; for (int i=0;i<D;i++){ float dd=fabsf(xb[i]-xf[i]); if(dd>maxd)maxd=dd; }
    CHECK(maxd < 0.5f, "flowblock BF16 close to F32");
    int bf=1; for (int i=0;i<D;i++) if(!isfinite(xb[i])) bf=0;
    CHECK(bf, "flowblock BF16 finite");
    wubumm_flowblock_close(bb);
    wubumm_flowblock_close(b2);
}

int main(void) {
    test_nf4();
    test_h3norm();
    test_mmrope();
    test_patchembed();
    test_matmul();
    test_rmsnorm();
    test_folded();
    test_gqa();
    test_qwen3();
    test_flowblock();
    printf("\n%d/%d tests passed\n", passed, tests);
    return passed == tests ? 0 : 1;
}
