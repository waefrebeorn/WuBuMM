// gemm_tiled.slang — Tiled FP32 GEMM with shared memory (coalesced + padded)
// C[M,N] = A[M,K] * B[N,K]  (B is row-major [N][K], i.e. transposed vs BLAS)
//
// BM=64, BN=64, BK=32, TM=4, TN=4, 256 threads, 16 accumulators/thread.
//
// 2026-11-25: the tile loads were uncoalesced. Indexing used
// `m_local = idx % BM; k_local = idx / BM`, so consecutive threads read
// addresses K floats apart and every 4-byte load pulled its own 32-byte
// sector: ~8x read amplification on the dominant GEMMs (FFN 221 ms/block,
// qkv 36 ms, out-proj 38 ms at ~2 TFLOPS). Now consecutive threads walk k
// (contiguous in memory) and the shared tiles are padded by one float so the
// compute-phase column reads do not collide in a bank.
//
// Push: {M, N, K, offset_A, offset_B, offset_C} (6 uint32s)
// Binding 0: A [M*K] float
// Binding 1: B [N*K] float
// Binding 2: C [M*N] float (output)

[[vk::binding(0)]] StructuredBuffer<float> A;
[[vk::binding(1)]] StructuredBuffer<float> B;
[[vk::binding(2)]] RWStructuredBuffer<float> C;
[[vk::push_constant]] uint params[6];

#define BM 64
#define BN 64
#define BK 32
#define TM 4
#define TN 4
#define NTHREADS ((BM/TM)*(BN/TN))
#define PAD 1

groupshared float As[BM][BK + PAD];
groupshared float Bs[BN][BK + PAD];

[numthreads((BM/TM)*(BN/TN), 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint M = params[0];
    uint N = params[1];
    uint K = params[2];
    uint offset_A = params[3];
    uint offset_B = params[4];
    uint offset_C = params[5];

    uint bx = gid.x;   // tile along N
    uint by = gid.y;   // tile along M

    uint tid_flat = ltid.x;               /* LOCAL index: SV_DispatchThreadID includes gid.x*NTHREADS */
    uint ty = tid_flat / (BN / TN);       /* 0..15 -> rows of the C tile */
    uint tx = tid_flat % (BN / TN);       /* 0..15 -> cols of the C tile */

    uint row = by * BM + ty * TM;
    uint col = bx * BN + tx * TN;

    float acc[TM][TN];
    for (uint i = 0; i < TM; i++)
        for (uint j = 0; j < TN; j++)
            acc[i][j] = 0.0;

    for (uint k_tile = 0; k_tile < K; k_tile += BK) {
        /* A tile: consecutive threads take consecutive k (coalesced reads). */
        uint num_loads_a = (BM * BK) / NTHREADS;
        for (uint load = 0; load < num_loads_a; load++) {
            uint idx = load * NTHREADS + tid_flat;
            uint m_local = idx / BK;
            uint k_local = idx % BK;
            uint m_global = by * BM + m_local;
            uint k_global = k_tile + k_local;
            As[m_local][k_local] =
                (m_global < M && k_global < K) ? A[offset_A + m_global * K + k_global] : 0.0;
        }

        /* B tile: same pattern, B is [N][K]. */
        uint num_loads_b = (BN * BK) / NTHREADS;
        for (uint load = 0; load < num_loads_b; load++) {
            uint idx = load * NTHREADS + tid_flat;
            uint n_local = idx / BK;
            uint k_local = idx % BK;
            uint n_global = bx * BN + n_local;
            uint k_global = k_tile + k_local;
            Bs[n_local][k_local] =
                (k_global < K && n_global < N) ? B[offset_B + n_global * K + k_global] : 0.0;
        }

        GroupMemoryBarrierWithGroupSync();

        for (uint k = 0; k < BK; k++) {
            float a_vals[TM];
            for (uint i = 0; i < TM; i++)
                a_vals[i] = As[ty * TM + i][k];

            float b_vals[TN];
            for (uint j = 0; j < TN; j++)
                b_vals[j] = Bs[tx * TN + j][k];

            for (uint i = 0; i < TM; i++)
                for (uint j = 0; j < TN; j++)
                    acc[i][j] += a_vals[i] * b_vals[j];
        }

        GroupMemoryBarrierWithGroupSync();
    }

    for (uint i = 0; i < TM; i++) {
        for (uint j = 0; j < TN; j++) {
            uint m_out = row + i;
            uint n_out = col + j;
            if (m_out < M && n_out < N) {
                C[offset_C + m_out * N + n_out] = acc[i][j];
            }
        }
    }
}
