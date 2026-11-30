// gemm_i8_rb.slang — fused INT8 dequantisation + register-blocked GEMM (WuBuMM, 2026-11-29)
//
// C[M,N] = A[M,K] * (B[N,K] * scale[N])^T
//
// The two shipped int8 kernels waste the thing we are short of:
//   dequant_i8.slang   — reads packed int8 + scales and WRITES a widened float32 matrix: a full
//                        extra read+write of the weight block, which is exactly what a step waits on.
//   gemm_i8.slang      — one thread per output, one byte unpacked per FMA, no shared memory.
//   gemm_i8_tiled.slang— 16x16 shared tile, but still ONE output element per thread, so every
//                        weight is re-fetched from shared for every output (no register reuse).
//
// This kernel keeps the packed int8 in flight: it is read once, dequantised into shared, and each
// thread accumulates a 4x4 register tile, so every staged weight value is reused 4 times and every
// activation value 4 times. The per-column scale is folded once at store
// (sum_k a*b*s == s*sum_k a*b, so this is algebraically identical to the per-FMA form).
//
// Layout contract is identical to the existing kernels, so callers are drop-in:
//   push  : { M, N, K, 0, 0, 0 }                     (uint)
//   bind 0: A [M*K] float32 row-major                (activations)
//   bind 1: B [(N*K+3)/4] uint32, 4 int8 per word, low byte = k%4==0
//   bind 2: scale [N] float32, one per output column
//   bind 3: C [M*N] float32 row-major
//
// Dispatch: ceil(M/64) x ceil(N/64), local_size 16x16 = 256 threads, 64x64 of C per workgroup.
// Shared: 2 x 64 x 16 floats = 8 KB per workgroup.

#version 450

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(push_constant) uniform PushConstants {
    uint M;
    uint N;
    uint K;
    uint pad0;
    uint pad1;
    uint pad2;
} pc;

layout(set = 0, binding = 0) readonly buffer A_BUF     { float a[]; } A;
layout(set = 0, binding = 1) readonly buffer B_BUF     { uint  w[]; } B;
layout(set = 0, binding = 2) readonly buffer SCALE_BUF { float s[]; } S;
layout(set = 0, binding = 3) writeonly buffer C_BUF    { float c[]; } C;

#define TILE     64u
#define BK       16u
#define RB        4u
#define NTHREADS 256u

shared float As[TILE][BK];
shared float Bs[TILE][BK];

int unpack_i8(uint word, uint byte_idx) {
    uint b = (word >> (byte_idx * 8u)) & 0xFFu;
    int  v = int(b);
    if (v >= 128) v -= 256;      // sign extend
    return v;
}

void main() {
    const uint lx   = gl_LocalInvocationID.x;               // 0..15 -> output columns
    const uint ly   = gl_LocalInvocationID.y;               // 0..15 -> output rows
    const uint tid  = ly * 16u + lx;
    const uint row0 = gl_WorkGroupID.x * TILE;              // first row of A and of C
    const uint col0 = gl_WorkGroupID.y * TILE;              // first row of B == first col of C
    const uint kstride = (pc.K + 3u) >> 2;                  // uint32 words per B row

    float acc[RB][RB];
    for (uint i = 0u; i < RB; ++i)
        for (uint j = 0u; j < RB; ++j)
            acc[i][j] = 0.0;

    for (uint k0 = 0u; k0 < pc.K; k0 += BK) {
        // stage A: TILE x BK floats, 4 per thread (coalesced: consecutive tid -> consecutive idx)
        for (uint idx = tid; idx < TILE * BK; idx += NTHREADS) {
            uint r  = idx / BK;
            uint kk = idx - r * BK;
            uint gr = row0 + r;
            uint gk = k0 + kk;
            As[r][kk] = (gr < pc.M && gk < pc.K) ? A.a[gr * pc.K + gk] : 0.0;
        }
        // stage B: TILE x BK int8 values dequantised once into shared, never widened in memory
        for (uint idx = tid; idx < TILE * BK; idx += NTHREADS) {
            uint r  = idx / BK;
            uint kk = idx - r * BK;
            uint gc = col0 + r;
            uint gk = k0 + kk;
            float v = 0.0;
            if (gc < pc.N && gk < pc.K) {
                uint word = B.w[gc * kstride + (gk >> 2)];
                v = float(unpack_i8(word, gk & 3u));
            }
            Bs[r][kk] = v;
        }
        barrier();

        for (uint kk = 0u; kk < BK; ++kk) {
            float av[RB], bv[RB];
            for (uint i = 0u; i < RB; ++i) av[i] = As[ly * RB + i][kk];
            for (uint j = 0u; j < RB; ++j) bv[j] = Bs[lx * RB + j][kk];
            for (uint i = 0u; i < RB; ++i)
                for (uint j = 0u; j < RB; ++j)
                    acc[i][j] += av[i] * bv[j];
        }
        barrier();
    }

    for (uint i = 0u; i < RB; ++i) {
        uint gr = row0 + ly * RB + i;
        if (gr >= pc.M) continue;
        for (uint j = 0u; j < RB; ++j) {
            uint gc = col0 + lx * RB + j;
            if (gc >= pc.N) continue;
            C.c[gr * pc.N + gc] = acc[i][j] * S.s[gc];
        }
    }
}
