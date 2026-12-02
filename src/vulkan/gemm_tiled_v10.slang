// gemm_tiled_v10 - shader 33's geometry (64x64 tile, same grid convention, same 3-buffer/6-push
// contract) but with 8x8 register blocking and half-precision shared tiles.
//
// Why this exists: shader 33 uses TM=TN=4, which gives 16 outputs per thread against 8 shared
// loads = 2.0 FMA per load, and its shared tiles are float. 8x8 blocking gives 64 outputs against
// 16 loads = 4.0 FMA per load, and half tiles halve the shared bytes and the bank traffic.
//
// Threshold probe: TM=8 TN=4 = 32 accumulators per thread (v9 is 8x8 = 64, shader 33 is 4x4 = 16).
// All-float variant: A and B are float storage buffers, so this kernel consumes the attention output and the
// f32 weights DIRECTLY - no widen, no f16 scratch, no half storage bindings. It exists because v7 and v8 both
// crash on submit while shader 33 (float A/B) does not, which makes half-typed input storage the remaining
// suspect. If this runs, the 8x8 blocking win is available with zero plumbing change.

[[vk::binding(0)]] StructuredBuffer<float> A;
[[vk::binding(1)]] StructuredBuffer<float> B;
[[vk::binding(2)]] RWStructuredBuffer<float> C;

[[vk::push_constant]] cbuffer Params {
    uint params[6];   // M, N, K, offset_A, offset_B, offset_C  (offsets in ELEMENTS)
};

#define BM 64
#define BN 64
#define BK 32
#define TM 8
#define TN 4
#define PAD 8

groupshared float As[BM][BK + PAD];
groupshared float Bs[BN][BK + PAD];

[numthreads((BM / TM) * (BN / TN), 1, 1)]   // 64 threads
void main(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    const uint M = params[0], N = params[1], K = params[2];
    const uint offA = params[3], offB = params[4], offC = params[5];

    // 8x8 threads over a 64x64 tile
    const uint tid = ltid.x;
    const uint tx = tid % (BN / TN);   // 0..7  -> columns
    const uint ty = tid / (BN / TN);   // 0..7  -> rows

    const uint row0 = gid.y * BM + ty * TM;
    const uint col0 = gid.x * BN + tx * TN;

    float acc[TM][TN];
    [unroll]
    for (uint i = 0; i < TM; ++i)
        [unroll]
        for (uint j = 0; j < TN; ++j)
            acc[i][j] = 0.0f;

    for (uint k_tile = 0; k_tile < K; k_tile += BK) {
        // stage A: 64 rows x BK, one element per thread per row-slice
        for (uint r = tid; r < BM; r += (BM / TM) * (BN / TN)) {
            uint grow = gid.y * BM + r;
            for (uint c = 0; c < BK; ++c) {
                uint gk = k_tile + c;
                As[r][c] = (grow < M && gk < K) ? A[offA + grow * K + gk] : 0.0f;
            }
        }
        // stage B: 64 cols x BK
        for (uint r = tid; r < BN; r += (BM / TM) * (BN / TN)) {
            uint gcol = gid.x * BN + r;
            for (uint c = 0; c < BK; ++c) {
                uint gk = k_tile + c;
                Bs[r][c] = (gcol < N && gk < K) ? B[offB + gcol * K + gk] : 0.0f;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint kk = 0; kk < BK; ++kk) {
            float a[TM];
            float b[TN];
            [unroll]
            for (uint i = 0; i < TM; ++i) a[i] = As[ty * TM + i][kk];
            [unroll]
            for (uint j = 0; j < TN; ++j) b[j] = Bs[tx * TN + j][kk];
            [unroll]
            for (uint i = 0; i < TM; ++i)
                [unroll]
                for (uint j = 0; j < TN; ++j)
                    acc[i][j] += a[i] * b[j];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    for (uint i = 0; i < TM; ++i) {
        uint grow = row0 + i;
        if (grow >= M) continue;
        for (uint j = 0; j < TN; ++j) {
            uint gcol = col0 + j;
            if (gcol >= N) continue;
            C[offC + grow * N + gcol] = acc[i][j];
        }
    }
}