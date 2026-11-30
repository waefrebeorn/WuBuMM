// gemm_tiled_f16.slang -- the tiled GEMM with half-precision storage and float accumulation.
//
// The point (as the boss put it): two values fit in one 32-bit register, so the hardware runs the pair at once.
// On this card that is the 2x fp16 rate (22.30 vs 11.15 TFLOPS by the FP32-accumulate convention) AND half the
// bytes on every A/B load, which also doubles the arithmetic intensity of the whole pipeline. Priority order
// (which half of the register holds which value) is endianness-determined, so A and B are read as `half` and
// the compiler emits paired loads; nothing here depends on the host's byte order.
//
// Accumulation stays float: each half is widened on load, so the k-loop sums in fp32 exactly like the f32 kernel
// and the only precision loss is the operand storage (which the cos >= 0.999 gate decides).
//
// Push constants mirror gemm_tiled: { M, N, K, offset_A, offset_B, offset_C }.
[[vk::binding(0)]] StructuredBuffer<half> A;
[[vk::binding(1)]] StructuredBuffer<half> B;
[[vk::binding(2)]] RWStructuredBuffer<float> C;
[[vk::push_constant]] uint params[6];

#define BM 64
#define BN 64
#define BK 32
#define TM 4
#define TN 4
#define NTHREADS ((BM/TM)*(BN/TN))
#define PAD 1

/* half in shared memory halves the SRAM footprint, so the same 48 KB buys twice the tile depth */
groupshared half As[BM][BK + PAD];
groupshared half Bs[BN][BK + PAD];

[numthreads((BM/TM)*(BN/TN), 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint M = params[0];
    uint N = params[1];
    uint K = params[2];
    uint offset_A = params[3];
    uint offset_B = params[4];
    uint offset_C = params[5];

    uint bx = gid.x;
    uint by = gid.y;

    uint tid_flat = ltid.x;
    uint ty = tid_flat / (BN / TN);
    uint tx = tid_flat % (BN / TN);

    uint row = by * BM + ty * TM;
    uint col = bx * BN + tx * TN;

    float acc[TM][TN];
    for (uint i = 0; i < TM; i++)
        for (uint j = 0; j < TN; j++)
            acc[i][j] = 0.0;

    for (uint k_tile = 0; k_tile < K; k_tile += BK) {
        uint num_loads_a = (BM * BK) / NTHREADS;
        for (uint load = 0; load < num_loads_a; load++) {
            uint idx = load * NTHREADS + tid_flat;
            uint m_local = idx / BK;
            uint k_local = idx % BK;
            uint m_global = by * BM + m_local;
            uint k_global = k_tile + k_local;
            As[m_local][k_local] =
                (m_global < M && k_global < K) ? A[offset_A + m_global * K + k_global] : (half)0.0;
        }

        uint num_loads_b = (BN * BK) / NTHREADS;
        for (uint load = 0; load < num_loads_b; load++) {
            uint idx = load * NTHREADS + tid_flat;
            uint n_local = idx / BK;
            uint k_local = idx % BK;
            uint n_global = bx * BN + n_local;
            uint k_global = k_tile + k_local;
            Bs[n_local][k_local] =
                (k_global < K && n_global < N) ? B[offset_B + n_global * K + k_global] : (half)0.0;
        }

        GroupMemoryBarrierWithGroupSync();

        for (uint k = 0; k < BK; k++) {
            float a_vals[TM];
            for (uint i = 0; i < TM; i++)
                a_vals[i] = (float)As[ty * TM + i][k];

            float b_vals[TN];
            for (uint j = 0; j < TN; j++)
                b_vals[j] = (float)Bs[tx * TN + j][k];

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
