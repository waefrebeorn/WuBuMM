// gemm_i8_raw.slang — INT8 to float32 GEMM (no scale multiplication)
// C[M,N] = A[M,K] * B[N,K]  where B is int8 stored as uint8, converted to float32
// This is for "fake INT8" checkpoints where the int8 values ARE the weights.
//
// Push constants: [M, N, K, pad0, pad1, pad2]
// Buffer 0: A [M*K] float32 (activations)
// Buffer 1: B [(N*K+3)/4] uint32 (packed int8 weights, 4 bytes per uint32)
// Buffer 2: scale [N] float32 (IGNORED — kept for compatibility)
// Buffer 3: C [M*N] float32 (output)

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

    float sum = 0.0;
    uint k_stride = (K + 3) / 4;

    for (uint k = 0; k < K; k++) {
        uint packed = b_packed[col * k_stride + k / 4];
        uint byte_val = (packed >> ((k % 4) * 8)) & 0xFFu;
        int int_val = int(byte_val);
        if (int_val >= 128) int_val -= 256;  // sign extend
        float b_val = float(int_val);  // NO scale multiplication
        sum += a[row * K + k] * b_val;
    }
    c[row * N + col] = sum;
}
