// gemm_simple.slang — Simple GEMM: C[M,N] = A[M,K] * B[N,K]
// Each thread computes one element of C
// No tiling, no shared memory — just straightforward computation
//
// Push constants: [M, N, K, offset_A, offset_B, offset_C]
// Buffer 0: A [M*K]
// Buffer 1: B [N*K]
// Buffer 2: C [M*N] (output)
//
// Dispatch: (M, N, 1) workgroups with local_size (1, 1, 1)

#version 450

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform PushConstants {
    uint M;
    uint N;
    uint K;
    uint offset_A;
    uint offset_B;
    uint offset_C;
};

layout(set = 0, binding = 0) buffer ABuf { float a[]; };
layout(set = 0, binding = 1) buffer BBuf { float b[]; };
layout(set = 0, binding = 2) buffer CBuf { float c[]; };

void main() {
    uint row = gl_GlobalInvocationID.x;
    uint col = gl_GlobalInvocationID.y;
    
    if (row >= M || col >= N) return;
    
    float sum = 0.0;
    for (uint k = 0; k < K; k++) {
        sum += a[row * K + k] * b[col * K + k];
    }
    c[row * N + col] = sum;
}
