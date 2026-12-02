// gemm_tiled_v8 - shader 33's geometry (64x64 tile, same grid convention, same 3-buffer/6-push
// contract) but with 8x8 register blocking and half-precision shared tiles.
//
// Why this exists: shader 33 uses TM=TN=4, which gives 16 outputs per thread against 8 shared
// loads = 2.0 FMA per load, and its shared tiles are float. 8x8 blocking gives 64 outputs against
// 16 loads = 4.0 FMA per load, and half tiles halve the shared bytes and the bank traffic.
//
// Unlike v7 (128x128, 256 threads) this keeps BM=BN=64 so the launch geometry is byte-for-byte the
// one shader 33 already uses - which isolates "is the 128 tile what crashes the submit" from
// "does the blocking actually pay".

[[vk::binding(0)]] StructuredBuffer<half>  A;
[[vk::binding(1)]] StructuredBuffer<half>  B;
[[vk::binding(2)]] RWStructuredBuffer<float> C;

[[vk::push_constant]] cbuffer Params {
    uint params[6];   // M, N, K, offset_A, offset_B, offset_C  (offsets in ELEMENTS)
};

#define BM 64
#define BN 64
#define BK 32
#define TM 8
#define TN 8
#define PAD 8

groupshared half As[BM][BK + PAD];
groupshared half Bs[BN][BK + PAD];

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
    for (uint i = 0; i < TM; ++i)
        for (uint j = 0; j < TN; ++j)
            acc[i][j] = 0.0f;

    for (uint k_tile = 0; k_tile < K; k_tile += BK) {
        // stage A: 64 rows x BK, one element per thread per row-slice
        for (uint r = tid; r < BM; r += (BM / TM) * (BN / TN)) {
            uint grow = gid.y * BM + r;
            for (uint c = 0; c < BK; ++c) {
                uint gk = k_tile + c;
                As[r][c] = (grow < M && gk < K) ? A[offA + grow * K + gk] : (half)0.0h;
            }
        }
        // stage B: 64 cols x BK
        for (uint r = tid; r < BN; r += (BM / TM) * (BN / TN)) {
            uint gcol = gid.x * BN + r;
            for (uint c = 0; c < BK; ++c) {
                uint gk = k_tile + c;
                Bs[r][c] = (gcol < N && gk < K) ? B[offB + gcol * K + gk] : (half)0.0h;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint kk = 0; kk < BK; ++kk) {
            half a[TM];
            half b[TN];
            for (uint i = 0; i < TM; ++i) a[i] = As[ty * TM + i][kk];
            for (uint j = 0; j < TN; ++j) b[j] = Bs[tx * TN + j][kk];
            for (uint i = 0; i < TM; ++i)
                for (uint j = 0; j < TN; ++j)
                    acc[i][j] += (float)a[i] * (float)b[j];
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
