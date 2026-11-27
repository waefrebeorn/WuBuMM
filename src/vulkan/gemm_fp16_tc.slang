// gemm_fp16_tc.slang — FP16 GEMM using subgroup MMA (tensor core simulation)
// C[M,N] = A[M,K] * B^T[N,K]
// Uses 16x16x16 tiling with shared memory
// Each workgroup = 16x16 threads = 256 threads
// Each workgroup computes a 16x16 tile of C
//
// Push: [M, N, K, stride_A, stride_B, stride_C]
// Binding 0: A [M*K] float16
// Binding 1: B [N*K] float16 (row-major)
// Binding 2: C [M*N] float32

#version 450

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(push_constant) uniform PushConstants {
    uint M;
    uint N;
    uint K;
    uint pad0;
    uint pad1;
    uint pad2;
} pc;

layout(binding = 0) readonly buffer A_BUF { float16_t data[]; } A;
layout(binding = 1) readonly buffer B_BUF { float16_t data[]; } B;
layout(binding = 2) writeonly buffer C_BUF { float data[]; } C;

shared float16_t sA[16][16];
shared float16_t sB[16][16];

void main() {
    uint gx = gl_WorkGroupID.x * 16 + gl_LocalInvocationID.x;
    uint gy = gl_WorkGroupID.y * 16 + gl_LocalInvocationID.y;
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    
    float sum = 0.0;
    uint num_tiles = (pc.K + 15) / 16;
    
    for (uint t = 0; t < num_tiles; t++) {
        // Cooperatively load 16x16 tile from A and B
        uint a_row = gx;
        uint a_col = t * 16 + ly;
        uint b_row = gy;
        uint b_col = t * 16 + lx;
        
        sA[lx][ly] = (a_row < pc.M && a_col < pc.K) ? A.data[a_row * pc.K + a_col] : float16_t(0.0);
        sB[ly][lx] = (b_row < pc.N && b_col < pc.K) ? B.data[b_row * pc.K + b_col] : float16_t(0.0);
        
        barrier();
        
        // Compute 16 partial products
        [[unroll]]
        for (uint k = 0; k < 16; k++) {
            sum += float(sA[lx][k]) * float(sB[k][ly]);
        }
        
        barrier();
    }
    
    if (gx < pc.M && gy < pc.N) {
        C.data[gx * pc.N + gy] = sum;
    }
}
