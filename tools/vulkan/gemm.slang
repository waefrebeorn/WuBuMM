// gemm.slang — simple F32 GEMM, C[M,N] = A[M,K] * B[N,K] (inner = K). No shared mem.
// Push constants are a flat uint array: params[0]=M, params[1]=N, params[2]=K.
// (Slang pads struct members to 16 bytes; a flat array avoids that mismatch.)
[[vk::binding(0)]] StructuredBuffer<float> A;
[[vk::binding(1)]] StructuredBuffer<float> B;
[[vk::binding(2)]] RWStructuredBuffer<float> C;
[[vk::push_constant]] uint params[8];

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint M = params[0];
    uint N = params[1];
    uint KK = params[2];
    uint row = tid.x;
    uint col = tid.y;
    if (row >= M || col >= N) return;
    float s = 0.0;
    for (uint k = 0; k < KK; k++) {
        s += A[row * KK + k] * B[col * KK + k];
    }
    C[row * N + col] = s;
}
