// gemm_tiled_v11 - generated: every accumulator is a distinct scalar and every shared-memory
// index is a literal, so the compiler has no array to place in Function (local) memory.
// v10 kept float acc[8][4] in Function storage (spirv-dis: %acc = OpVariable ... Function),
// which means the FMAs never ran in registers at all. This kernel exists to fix that.

[[vk::binding(0)]] StructuredBuffer<float> A;
[[vk::binding(1)]] StructuredBuffer<float> B;
[[vk::binding(2)]] RWStructuredBuffer<float> C;
[[vk::push_constant]] cbuffer Params { uint params[6]; };

#define BM 64
#define BN 64
#define BK 32
#define TM 8
#define TN 4
#define PAD 8
#define NT 128

groupshared float As[BM][BK + PAD];
groupshared float Bs[BN][BK + PAD];

[numthreads(NT, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    const uint M = params[0], N = params[1], K = params[2];
    const uint offA = params[3], offB = params[4], offC = params[5];
    const uint tid = ltid.x;
    const uint tx = tid % (BN / TN);
    const uint ty = tid / (BN / TN);
    const uint row0 = gid.y * BM + ty * TM;
    const uint col0 = gid.x * BN + tx * TN;

    float acc00 = 0.0f;
    float acc01 = 0.0f;
    float acc02 = 0.0f;
    float acc03 = 0.0f;
    float acc10 = 0.0f;
    float acc11 = 0.0f;
    float acc12 = 0.0f;
    float acc13 = 0.0f;
    float acc20 = 0.0f;
    float acc21 = 0.0f;
    float acc22 = 0.0f;
    float acc23 = 0.0f;
    float acc30 = 0.0f;
    float acc31 = 0.0f;
    float acc32 = 0.0f;
    float acc33 = 0.0f;
    float acc40 = 0.0f;
    float acc41 = 0.0f;
    float acc42 = 0.0f;
    float acc43 = 0.0f;
    float acc50 = 0.0f;
    float acc51 = 0.0f;
    float acc52 = 0.0f;
    float acc53 = 0.0f;
    float acc60 = 0.0f;
    float acc61 = 0.0f;
    float acc62 = 0.0f;
    float acc63 = 0.0f;
    float acc70 = 0.0f;
    float acc71 = 0.0f;
    float acc72 = 0.0f;
    float acc73 = 0.0f;

    for (uint k_tile = 0; k_tile < K; k_tile += BK) {
        for (uint r = tid; r < BM; r += NT) {
            uint grow = gid.y * BM + r;
            for (uint c = 0; c < BK; ++c) {
                uint gk = k_tile + c;
                As[r][c] = (grow < M && gk < K) ? A[offA + grow * K + gk] : 0.0f;
            }
        }
        for (uint r = tid; r < BN; r += NT) {
            uint gcol = gid.x * BN + r;
            for (uint c = 0; c < BK; ++c) {
                uint gk = k_tile + c;
                Bs[r][c] = (gcol < N && gk < K) ? B[offB + gcol * K + gk] : 0.0f;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint kk = 0; kk < BK; ++kk) {
            float va0 = As[ty * TM + 0][kk];
            float va1 = As[ty * TM + 1][kk];
            float va2 = As[ty * TM + 2][kk];
            float va3 = As[ty * TM + 3][kk];
            float va4 = As[ty * TM + 4][kk];
            float va5 = As[ty * TM + 5][kk];
            float va6 = As[ty * TM + 6][kk];
            float va7 = As[ty * TM + 7][kk];
            float vb0 = Bs[tx * TN + 0][kk];
            float vb1 = Bs[tx * TN + 1][kk];
            float vb2 = Bs[tx * TN + 2][kk];
            float vb3 = Bs[tx * TN + 3][kk];
            acc00 += va0 * vb0;
            acc01 += va0 * vb1;
            acc02 += va0 * vb2;
            acc03 += va0 * vb3;
            acc10 += va1 * vb0;
            acc11 += va1 * vb1;
            acc12 += va1 * vb2;
            acc13 += va1 * vb3;
            acc20 += va2 * vb0;
            acc21 += va2 * vb1;
            acc22 += va2 * vb2;
            acc23 += va2 * vb3;
            acc30 += va3 * vb0;
            acc31 += va3 * vb1;
            acc32 += va3 * vb2;
            acc33 += va3 * vb3;
            acc40 += va4 * vb0;
            acc41 += va4 * vb1;
            acc42 += va4 * vb2;
            acc43 += va4 * vb3;
            acc50 += va5 * vb0;
            acc51 += va5 * vb1;
            acc52 += va5 * vb2;
            acc53 += va5 * vb3;
            acc60 += va6 * vb0;
            acc61 += va6 * vb1;
            acc62 += va6 * vb2;
            acc63 += va6 * vb3;
            acc70 += va7 * vb0;
            acc71 += va7 * vb1;
            acc72 += va7 * vb2;
            acc73 += va7 * vb3;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (row0 + 0 < M) {
        if (col0 + 0 < N) C[offC + (row0 + 0) * N + col0 + 0] = acc00;
        if (col0 + 1 < N) C[offC + (row0 + 0) * N + col0 + 1] = acc01;
        if (col0 + 2 < N) C[offC + (row0 + 0) * N + col0 + 2] = acc02;
        if (col0 + 3 < N) C[offC + (row0 + 0) * N + col0 + 3] = acc03;
    }
    if (row0 + 1 < M) {
        if (col0 + 0 < N) C[offC + (row0 + 1) * N + col0 + 0] = acc10;
        if (col0 + 1 < N) C[offC + (row0 + 1) * N + col0 + 1] = acc11;
        if (col0 + 2 < N) C[offC + (row0 + 1) * N + col0 + 2] = acc12;
        if (col0 + 3 < N) C[offC + (row0 + 1) * N + col0 + 3] = acc13;
    }
    if (row0 + 2 < M) {
        if (col0 + 0 < N) C[offC + (row0 + 2) * N + col0 + 0] = acc20;
        if (col0 + 1 < N) C[offC + (row0 + 2) * N + col0 + 1] = acc21;
        if (col0 + 2 < N) C[offC + (row0 + 2) * N + col0 + 2] = acc22;
        if (col0 + 3 < N) C[offC + (row0 + 2) * N + col0 + 3] = acc23;
    }
    if (row0 + 3 < M) {
        if (col0 + 0 < N) C[offC + (row0 + 3) * N + col0 + 0] = acc30;
        if (col0 + 1 < N) C[offC + (row0 + 3) * N + col0 + 1] = acc31;
        if (col0 + 2 < N) C[offC + (row0 + 3) * N + col0 + 2] = acc32;
        if (col0 + 3 < N) C[offC + (row0 + 3) * N + col0 + 3] = acc33;
    }
    if (row0 + 4 < M) {
        if (col0 + 0 < N) C[offC + (row0 + 4) * N + col0 + 0] = acc40;
        if (col0 + 1 < N) C[offC + (row0 + 4) * N + col0 + 1] = acc41;
        if (col0 + 2 < N) C[offC + (row0 + 4) * N + col0 + 2] = acc42;
        if (col0 + 3 < N) C[offC + (row0 + 4) * N + col0 + 3] = acc43;
    }
    if (row0 + 5 < M) {
        if (col0 + 0 < N) C[offC + (row0 + 5) * N + col0 + 0] = acc50;
        if (col0 + 1 < N) C[offC + (row0 + 5) * N + col0 + 1] = acc51;
        if (col0 + 2 < N) C[offC + (row0 + 5) * N + col0 + 2] = acc52;
        if (col0 + 3 < N) C[offC + (row0 + 5) * N + col0 + 3] = acc53;
    }
    if (row0 + 6 < M) {
        if (col0 + 0 < N) C[offC + (row0 + 6) * N + col0 + 0] = acc60;
        if (col0 + 1 < N) C[offC + (row0 + 6) * N + col0 + 1] = acc61;
        if (col0 + 2 < N) C[offC + (row0 + 6) * N + col0 + 2] = acc62;
        if (col0 + 3 < N) C[offC + (row0 + 6) * N + col0 + 3] = acc63;
    }
    if (row0 + 7 < M) {
        if (col0 + 0 < N) C[offC + (row0 + 7) * N + col0 + 0] = acc70;
        if (col0 + 1 < N) C[offC + (row0 + 7) * N + col0 + 1] = acc71;
        if (col0 + 2 < N) C[offC + (row0 + 7) * N + col0 + 2] = acc72;
        if (col0 + 3 < N) C[offC + (row0 + 7) * N + col0 + 3] = acc73;
    }
}
