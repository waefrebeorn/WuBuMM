// gemm_tiled_v7: 8x8 register blocking with a half-precision shared operand arena.
//
// Why this exists (see SHADER33_REGISTER_AND_CACHE_OPTIMIZATION_2026-12-02.md):
//   shader 33 is BM=BN=64, BK=32, TM=TN=4. Each thread computes 16 outputs, so per k-step it does
//   16 FMAs against 4+4=8 shared loads -> 2.0 FMA per load. Load-bound by construction.
//   Here TM=TN=8: 64 accumulators, 64 FMA against 16 loads -> 4.0 FMA per load, twice the arithmetic
//   intensity for identical shared traffic. The shared tiles are `half`, halving shared bytes and
//   bank traffic and halving the global operand footprint, while the accumulator stays float.
//
// Contract is unchanged from 33: C[m,n] = sum_k A[m,k] * B[n,k], with
//   A: StructuredBuffer<half>,  B: StructuredBuffer<half>,  C: RWStructuredBuffer<float>
// and the same six push words, so a call site can switch kernels without changing its push block.

#define BM 128
#define BN 128
#define BK 16
#define TM 8
#define TN 8
#define PAD 8

[[vk::binding(0)]] StructuredBuffer<half> A;
[[vk::binding(1)]] StructuredBuffer<half> B;
[[vk::binding(2)]] RWStructuredBuffer<float> C;
[[vk::push_constant]] uint params[6];

groupshared half As[BM][BK + PAD];
groupshared half Bs[BN][BK + PAD];

[numthreads((BM / TM) * (BN / TN), 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID)
{
    uint M = params[0];
    uint N = params[1];
    uint K = params[2];
    uint offset_A = params[3];
    uint offset_B = params[4];
    uint offset_C = params[5];

    uint tid_flat = ltid.x;
    uint ty = tid_flat / (BN / TN);   // 0..15
    uint tx = tid_flat % (BN / TN);   // 0..15

    uint row0 = gid.y * BM + ty * TM;
    uint col0 = gid.x * BN + tx * TN;

    float acc[TM][TN];
    for (uint i = 0; i < TM; i++)
        for (uint j = 0; j < TN; j++)
            acc[i][j] = 0.0f;

    // 256 threads stage BM*BK = 2048 halves as A and BN*BK = 2048 as B: 8 each.
    const uint load_count = (BM * BK) / ((BM / TM) * (BN / TN));   // 8
    const uint lty = tid_flat / ((BN / TN) * (TM));                // staging row group
    const uint ltx = tid_flat % ((BN / TN) * (TM));

    for (uint k_tile = 0; k_tile < K; k_tile += BK) {
        // stage A rows: BM rows x BK cols
        for (uint l = 0; l < load_count; l++) {
            uint idx  = tid_flat + l * 256;
            uint r    = idx / BK;
            uint c    = idx % BK;
            uint grow = gid.y * BM + r;
            uint gk   = k_tile + c;
            half v = (half)0.0h;
            if (grow < M && gk < K)
                v = A[offset_A + uint(grow) * K + gk];
            As[r][c] = v;
        }
        // stage B rows: BN rows x BK cols
        for (uint l = 0; l < load_count; l++) {
            uint idx  = tid_flat + l * 256;
            uint r    = idx / BK;
            uint c    = idx % BK;
            uint grow = gid.x * BN + r;
            uint gk   = k_tile + c;
            half v = (half)0.0h;
            if (grow < N && gk < K)
                v = B[offset_B + uint(grow) * K + gk];
            Bs[r][c] = v;
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint kk = 0; kk < BK; kk++) {
            float a[TM];
            float b[TN];
            for (uint i = 0; i < TM; i++) a[i] = (float)As[ty * TM + i][kk];
            for (uint j = 0; j < TN; j++) b[j] = (float)Bs[tx * TN + j][kk];
            for (uint i = 0; i < TM; i++)
                for (uint j = 0; j < TN; j++)
                    acc[i][j] += a[i] * b[j];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    for (uint i = 0; i < TM; i++) {
        uint grow = row0 + i;
        if (grow >= M) continue;
        for (uint j = 0; j < TN; j++) {
            uint gcol = col0 + j;
            if (gcol >= N) continue;
            C[offset_C + uint(grow) * N + gcol] = acc[i][j];
        }
    }
}
