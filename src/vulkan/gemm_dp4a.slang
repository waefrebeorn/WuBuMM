// gemm_dp4a.slang — int8 x int8 -> f32 GEMM using dot4add_i8packed, no cooperative matrix involved.
//
// This exists because the KHR int8 cooperative-matrix path destroys the device on this card (see
// knowledge/wubumm/FUSED_INT8_VS_F16_DECISION_2026-12-01.md). DP4A is a plain integer instruction, so if int8 is going
// to pay anywhere it has to pay here.
//
// 64x64 output tile per workgroup, 256 threads, each thread owns a 4x4 micro-tile. The K loop advances 32 bytes at a
// time through shared tiles, and the inner loop is eight packed-word dot products per accumulator.
//
// Bindings: 0 = A int8 [M][K] row-major, 1 = W int8 [N][K] row-major, 2 = C f32 [M][N]. Push: M, N, K, flags.
// Requires M % 64 == 0, N % 64 == 0, K % 32 == 0 (K % 4 == 0 for the packed loads).
#version 460


layout(local_size_x = 256) in;

layout(set = 0, binding = 0) readonly buffer Abuf { uint Aw[]; };
layout(set = 0, binding = 1) readonly buffer Wbuf { uint Ww[]; };
layout(set = 0, binding = 2) writeonly buffer Cbuf { float C[]; };

layout(push_constant) uniform PC { uint M; uint N; uint K; uint flags; } pc;

#define BM 64
#define BN 64
#define BK 32
#define WORDS (BK / 4)

shared uint sA[BM * WORDS];   /* 64 rows x 8 packed words = 2 KB */
shared uint sW[BN * WORDS];

void main() {
    const uint tid  = gl_LocalInvocationID.x;
    const uint m0   = gl_WorkGroupID.y * BM;
    const uint n0   = gl_WorkGroupID.x * BN;
    const uint tr   = tid / 16u;          /* 0..15 */
    const uint tc   = tid % 16u;

    int acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) acc[i][j] = 0;

    const uint kw = pc.K / 4u;            /* packed words per row */

    for (uint k0 = 0u; k0 < pc.K; k0 += BK) {
        /* 512 words per tile / 256 threads = 2 each */
        for (uint t = 0u; t < 2u; t++) {
            const uint idx = tid * 2u + t;      /* 0..511 */
            const uint r   = idx / WORDS;       /* 0..63 */
            const uint w   = idx % WORDS;
            sA[idx] = Aw[(m0 + r) * kw + (k0 / 4u) + w];
            sW[idx] = Ww[(n0 + r) * kw + (k0 / 4u) + w];
        }
        barrier();

        for (uint kk = 0u; kk < WORDS; kk++) {
            uint a[4];
            for (uint i = 0u; i < 4u; i++) a[i] = sA[(tr * 4u + i) * WORDS + kk];
            for (uint j = 0u; j < 4u; j++) {
                const uint bw = sW[(tc * 4u + j) * WORDS + kk];
                for (uint i = 0u; i < 4u; i++) acc[i][j] = __dp4a(int(a[i]), int(bw), acc[i][j]);
            }
        }
        barrier();
    }

    for (uint i = 0u; i < 4u; i++) {
        const uint row = m0 + tr * 4u + i;
        for (uint j = 0u; j < 4u; j++)
            C[row * pc.N + (n0 + tc * 4u + j)] = float(acc[i][j]);
    }
}
