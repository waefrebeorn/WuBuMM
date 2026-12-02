// gemm_tiled.slang — Tiled FP32 GEMM with shared memory (coalesced, padded, register-blocked)
// C[M,N] = A[M,K] * B[N,K]  (B is row-major [N][K], i.e. transposed vs BLAS)
//
// Push: {M, N, K, offset_A, offset_B, offset_C} (6 uint32s)
// Binding 0: A [M*K] float   Binding 1: B [N*K] float   Binding 2: C [M*N] float
// Grid:  ((N+63)/64, (M+63)/64)  — unchanged, so every caller keeps its dispatch size.
//
// 2026-12-02 RE-BLOCKING. The previous form was BM=BN=64, TM=TN=4, 256 threads: 16
// accumulators per thread, i.e. 8 shared-memory loads for every 16 FMAs (2 FMA per LDS).
// Measured on this card that runs the seven H3 weight GEMMs at 4.06 TFLOP/s against an
// 11.15 TFLOP/s FFMA roof — 36% — and the kernel is issue-bound, not bandwidth-bound
// (arithmetic intensity is in the thousands of FLOP/byte for M=909, so a memory story is
// arithmetically excluded).
//
// Now: TM=TN=8 => 64 accumulators per thread and 16 LDS per 64 FMAs (4 FMA per LDS), with
// the same 64x64 block tile so the dispatch grid is untouched. 64 threads per workgroup
// (2 warps) instead of 256; with 1680 workgroups for M=909,N=7168 there is no shortage of
// resident blocks to hide latency.
//
// The tile loads are float4 and stay coalesced: consecutive threads walk k, which is
// contiguous. Bounds are checked per element, so a partial K tail or a partial row still
// reads 0 rather than out of range.
//
// Summation order changes versus the old kernel (it accumulates in 8x8 register blocks with
// the same k order, so the per-output dot product is unchanged in order; only the tile-walk
// is different) — verify with cos versus the reference latent, not by assumption.
[[vk::binding(0)]] StructuredBuffer<float> A;
[[vk::binding(1)]] StructuredBuffer<float> B;
[[vk::binding(2)]] RWStructuredBuffer<float> C;
[[vk::push_constant]] uint params[6];

#define BM 64
#define BN 64
#define BK 32
#define TM 8
#define TN 8
#define NTHREADS ((BM / TM) * (BN / TN))   /* 64 */
#define PAD 1

groupshared float As[BM][BK + PAD];
groupshared float Bs[BN][BK + PAD];

[numthreads((BM / TM) * (BN / TN), 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    const uint M = params[0];
    const uint N = params[1];
    const uint K = params[2];
    const uint offset_A = params[3];
    const uint offset_B = params[4];
    const uint offset_C = params[5];

    const uint bx = gid.x;      /* tile along N */
    const uint by = gid.y;      /* tile along M */
    const uint tid = ltid.x;
    const uint ty = tid / (BN / TN);   /* 0..7  -> 8-row strip of the C tile */
    const uint tx = tid % (BN / TN);   /* 0..7  -> 8-col strip */

    const uint row = by * BM + ty * TM;
    const uint col = bx * BN + tx * TN;

    float acc[TM][TN];
    for (uint i = 0; i < TM; i++)
        for (uint j = 0; j < TN; j++)
            acc[i][j] = 0.0;

    /* Vectorised tile loads: 4 floats per access, consecutive threads walk k. */
    const uint NLOAD4 = (BM * BK) / 4 / NTHREADS;   /* 8 per thread for A and for B */
    for (uint k_tile = 0; k_tile < K; k_tile += BK) {
        for (uint load = 0; load < NLOAD4; load++) {
            uint i4 = load * NTHREADS + tid;          /* 0 .. BM*BK/4-1 */
            uint m_local = i4 / (BK / 4);
            uint k_local = (i4 % (BK / 4)) * 4;
            uint m_global = by * BM + m_local;
            uint k_global = k_tile + k_local;
            if (m_global < M && k_global + 3 < K) {
                uint base = offset_A + m_global * K + k_global;
                As[m_local][k_local + 0] = A[base + 0];
                As[m_local][k_local + 1] = A[base + 1];
                As[m_local][k_local + 2] = A[base + 2];
                As[m_local][k_local + 3] = A[base + 3];
            } else {
                for (uint t = 0; t < 4; t++)
                    As[m_local][k_local + t] = (m_global < M && k_global + t < K)
                                             ? A[offset_A + m_global * K + k_global + t] : 0.0;
            }
            uint n_local = i4 / (BK / 4);
            uint n_global = bx * BN + n_local;
            if (n_global < N && k_global + 3 < K) {
                uint base = offset_B + n_global * K + k_global;
                Bs[n_local][k_local + 0] = B[base + 0];
                Bs[n_local][k_local + 1] = B[base + 1];
                Bs[n_local][k_local + 2] = B[base + 2];
                Bs[n_local][k_local + 3] = B[base + 3];
            } else {
                for (uint t = 0; t < 4; t++)
                    Bs[n_local][k_local + t] = (n_global < N && k_global + t < K)
                                             ? B[offset_B + n_global * K + k_global + t] : 0.0;
            }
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
            if (m_out < M && n_out < N)
                C[offset_C + m_out * N + n_out] = acc[i][j];
        }
    }
}

// ============================ RESULT (2026-12-02) ============================
// MEASURED REGRESSION - DO NOT SHIP AS IS.
//   original  (TM=TN=4, 256 threads, 64x64 tile): shader 33 avg 24.61 ms/call, step 23,423 ms
//   this file (TM=TN=8,  64 threads, 64x64 tile): shader 33 avg 28.93 ms/call, step 24,867 ms
//   -> 17.5% slower on the GEMM, 6.2% slower on the step.
//
// WHY: register blocking went up (16 -> 64 accumulators/thread, 2 -> 4 FMA per shared load, which
// was the intended win) but the BLOCK TILE stayed 64x64, so the workgroup fell from 256 threads
// (8 warps) to 64 threads (2 warps) while groupshared stayed at 64*33*4*2 = 16.9 KB per block.
// Occupancy is limited by shared memory per block, so warps resident per SM dropped roughly 4x and
// the extra ILP could not pay for the lost latency hiding.
//
// The research (RESEARCH_LOOP_5_gemm_code_match.md, hop 2) says the sweep centre is an 8x8 register
// block WITH a 128x128 block tile and 256 threads, which keeps 8 warps and raises shared memory to
// 33.8 KB per block (needs the >48 KB workgroup limit queried, or a BK of 16). That version needs
// the dispatch grid changed at every call site ((N+63)/64 -> (N+127)/128), so it must be gated
// standalone before it goes near the engine.
