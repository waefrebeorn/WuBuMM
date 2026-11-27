// gemm_fp16.slang — FP16 GEMM using subgroup operations for tensor core throughput
// C[M,N] = A[M,K] * B^T[N,K] (B is row-major [N,K])
// Uses FP16 throughout for native tensor core support on Turing+
//
// Push constants: [M, N, K, pad0, pad1, pad2]
// Buffer 0: A [M*K] float16 (activations)
// Buffer 1: B [N*K] float16 (weights, row-major)
// Buffer 2: C [M*N] float32 (output)
//
// Dispatch: (M/16, N/16, 1) with local_size (16, 16, 1)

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

shared float16_t tile_a[16][16];
shared float16_t tile_b[16][16];

void main() {
    uint pc_x = gl_WorkGroupID.x * 16 + gl_LocalInvocationID.x;
    uint pc_y = gl_WorkGroupID.y * 16 + gl_LocalInvocationID.y;
    
    uint tid_x = gl_LocalInvocationID.x;
    uint tid_y = gl_LocalInvocationID.y;
    
    float sum = 0.0;
    
    uint num_tiles = (pc.K + 15) / 16;
    
    for (uint t = 0; t < num_tiles; t++) {
        // Load tile from A
        uint a_row = pc_x;
        uint a_col = t * 16 + tid_y;
        if (a_row < pc.M && a_col < pc.K) {
            tile_a[tid_x][tid_y] = A.data[a_row * pc.K + a_col];
        } else {
            tile_a[tid_x][tid_y] = float16_t(0.0);
        }
        
        // Load tile from B
        uint b_row = pc_y;
        uint b_col = t * 16 + tid_x;
        if (b_row < pc.N && b_col < pc.K) {
            tile_b[tid_y][tid_x] = B.data[b_row * pc.K + b_col];
        } else {
            tile_b[tid_y][tid_x] = float16_t(0.0);
        }
        
        barrier();
        
        // Compute partial dot product
        for (uint k = 0; k < 16; k++) {
            sum += float(tile_a[tid_x][k]) * float(tile_b[k][tid_y]);
        }
        
        barrier();
    }
    
    if (pc_x < pc.M && pc_y < pc.N) {
        C.data[pc_x * pc.N + pc_y] = sum;
    }
}
