// gemm_i8.slang — Fused INT8 dequantization + GEMM (packed int4 format)
// C[M,N] = A[M,K] * dequant(B[N,K], scale[N])
// Each thread computes one element of C
//
// Weights are packed 4-per-uint32: byte0 in bits 0-7, byte1 in 8-15, etc.
// Sign extension: if byte >= 128, subtract 256
//
// Push constants: [M, N, K, pad0, pad1, pad2]
// Buffer 0: A [M*K] float32 (activations, row-major)
// Buffer 1: B [(N*K+3)/4] uint32 (packed int8 weights, 4 bytes per uint32)
// Buffer 2: scale [N] float32 (per-row dequant scale factor)
// Buffer 3: C [M*N] float32 (output, row-major)
//
// Dispatch: (M, N, 1) with local_size (1, 1, 1)

#version 450

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform PushConstants {
    uint M;
    uint N;
    uint K;
    uint pad0;
    uint pad1;
    uint pad2;
};

layout(set = 0, binding = 0) readonly buffer ABuf { float a[]; };
layout(set = 0, binding = 1) readonly buffer BBuf { uint b_packed[]; };
layout(set = 0, binding = 2) readonly buffer ScaleBuf { float scale[]; };
layout(set = 0, binding = 3) buffer CBuf { float c[]; };

void main() {
    uint row = gl_GlobalInvocationID.x;
    uint col = gl_GlobalInvocationID.y;

    if (row >= M || col >= N) return;

    float s = scale[col];
    float sum = 0.0;
    uint k_stride = (K + 3) / 4;  // uint32 elements per row of B

    for (uint k = 0; k < K; k++) {
        uint packed = b_packed[col * k_stride + k / 4];
        uint byte_val = (packed >> ((k % 4) * 8)) & 0xFFu;
        int int_val = int(byte_val);
        if (int_val >= 128) int_val -= 256;  // sign extend
        float b_val = float(int_val) * s;
        sum += a[row * K + k] * b_val;
    }
    c[row * N + col] = sum;
}
