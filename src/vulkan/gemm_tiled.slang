// gemm_tiled.slang — Tiled FP32 GEMM with shared memory
// C[M,N] = A[M,K] * B[N,K]  (B is transposed relative to standard BLAS)
// Each block computes a BM x BN tile of C
// Each thread computes TM x TN elements of the tile
//
// Tuning params for RTX 2080 SUPER (Turing, 96KB shared mem per SM):
// BM = 64, BN = 64, BK = 16, TM = 4, TN = 4
// Threads per block: (BM/TM) * (BN/TN) = 16 * 16 = 256
// Shared mem: (BM*BK + BN*BK) * 4 = (64*16 + 64*16) * 4 = 8192 bytes
// Registers: TM*TN = 16 per thread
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
#define BK 16
#define TM 4
#define TN 4

groupshared float As[BK][BM];   // transposed: As[k][m] for coalesced access
groupshared float Bs[BK][BN];

[numthreads((BM/TM)*(BN/TN), 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint M = params[0];
    uint N = params[1];
    uint K = params[2];
    uint offset_A = params[3];
    uint offset_B = params[4];
    uint offset_C = params[5];

    // Block indices
    uint bx = gid.x;  // N dimension (columns of C)
    uint by = gid.y;  // M dimension (rows of C)

    // Thread indices within block
    uint tid_flat = ltid.x;  // LOCAL 0..255; SV_DispatchThreadID includes gid.x*256
    uint ty = tid_flat / (BN / TN);  // row within tile (0..BM/TM-1)
    uint tx = tid_flat % (BN / TN);  // col within tile (0..BN/TN-1)

    // Starting position in A and B
    uint row = by * BM + ty * TM;  // starting row in A/C
    uint col = bx * BN + tx * TN;  // starting col in B/C

    float acc[TM][TN];
    for (uint i = 0; i < TM; i++)
        for (uint j = 0; j < TN; j++)
            acc[i][j] = 0.0;

    // Loop over K dimension in tiles of BK
    for (uint k_tile = 0; k_tile < K; k_tile += BK) {
        // Load tile of A into shared memory (transposed)
        // Each thread loads multiple elements
        uint num_loads_a = (BM * BK) / ((BM/TM)*(BN/TN));
        uint load_idx_a = tid_flat;
        for (uint load = 0; load < num_loads_a; load++) {
            uint idx = load * ((BM/TM)*(BN/TN)) + load_idx_a;
            if (idx < BM * BK) {
                uint m_local = idx % BM;
                uint k_local = idx / BM;
                uint m_global = by * BM + m_local;
                uint k_global = k_tile + k_local;
                if (m_global < M && k_global < K)
                    As[k_local][m_local] = A[offset_A + m_global * K + k_global];
                else
                    As[k_local][m_local] = 0.0;
            }
        }

        // Load tile of B into shared memory
        uint num_loads_b = (BN * BK) / ((BM/TM)*(BN/TN));
        uint load_idx_b = tid_flat;
        for (uint load = 0; load < num_loads_b; load++) {
            uint idx = load * ((BM/TM)*(BN/TN)) + load_idx_b;
            if (idx < BN * BK) {
                uint n_local = idx % BN;
                uint k_local = idx / BN;
                uint k_global = k_tile + k_local;
                uint n_global = bx * BN + n_local;
                if (k_global < K && n_global < N)
                    Bs[k_local][n_local] = B[offset_B + n_global * K + k_global];
                else
                    Bs[k_local][n_local] = 0.0;
            }
        }

        GroupMemoryBarrierWithGroupSync();

        // Compute partial dot products
        for (uint k = 0; k < BK; k++) {
            // Load A values for this thread's row
            float a_vals[TM];
            for (uint i = 0; i < TM; i++)
                a_vals[i] = As[k][ty * TM + i];

            // Load B values for this thread's column
            float b_vals[TN];
            for (uint j = 0; j < TN; j++)
                b_vals[j] = Bs[k][tx * TN + j];

            // Accumulate
            for (uint i = 0; i < TM; i++)
                for (uint j = 0; j < TN; j++)
                    acc[i][j] += a_vals[i] * b_vals[j];
        }

        GroupMemoryBarrierWithGroupSync();
    }

    // Write results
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
