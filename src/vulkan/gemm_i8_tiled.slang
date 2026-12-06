// gemm_i8_tiled.slang — Tiled INT8 GEMM with shared memory
// C[M,N] = A[M,K] * dequant(B[N,K], scale[N])
// Uses 16x16 tile with shared memory for coalesced access
// Each workgroup computes a 16x16 tile of C
//
// Push constants: [M, N, K, pad0, pad1, pad2]
// Buffer 0: A [M*K] float32 (activations)
// Buffer 1: B [(N*K+3)/4] uint32 (packed int8 weights, 4 bytes per uint32)
// Buffer 2: scale [N] float32 (per-row dequant scale factor)
// Buffer 3: C [M*N] float32 (output)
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

layout(binding = 0) readonly buffer A_BUF { float data[]; } A;
layout(binding = 1) readonly buffer B_BUF { uint data[]; } B;
layout(binding = 2) readonly buffer SCALE_BUF { float data[]; } scale;
layout(binding = 3) writeonly buffer C_BUF { float data[]; } C;

shared float tile_a[16][16];
shared float tile_b[16][16];

// Unpack INT8 from packed uint32
int unpack_int8(uint packed, uint idx) {
    uint byte_val = (packed >> (idx * 8)) & 0xFFu;
    // Sign extend
    if (byte_val >= 128u) {
        return int(byte_val) - 256;
    }
    return int(byte_val);
}

void main() {
    uint gx = gl_WorkGroupID.x * 16 + gl_LocalInvocationID.x;
    uint gy = gl_WorkGroupID.y * 16 + gl_LocalInvocationID.y;
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    
    float sum = 0.0;
    uint num_tiles = (pc.K + 15) / 16;
    
    for (uint t = 0; t < num_tiles; t++) {
        // Load tile from A (coalesced: consecutive threads load consecutive elements)
        uint a_row = gx;
        uint a_col = t * 16 + ly;
        if (a_row < pc.M && a_col < pc.K) {
            tile_a[lx][ly] = A.data[a_row * pc.K + a_col];
        } else {
            tile_a[lx][ly] = 0.0;
        }
        
        // Load tile from B (packed INT8)
        // B is [N, K] packed as uint32 (4 bytes per uint32)
        // Row gy, column t*16+lx
        uint b_row = gy;
        uint b_col_start = t * 16 + lx;
        if (b_row < pc.N && b_col_start < pc.K) {
            // Each uint32 contains 4 INT8 values
            uint word_idx = b_row * ((pc.K + 3) / 4) + (b_col_start / 4);
            uint byte_idx = b_col_start % 4;
            int val = unpack_int8(B.data[word_idx], byte_idx);
            float s = (b_row < pc.N) ? scale.data[b_row] : 0.0;
            tile_b[ly][lx] = float(val) * s;
        } else {
            tile_b[ly][lx] = 0.0;
        }
        
        barrier();
        
        // Compute partial dot product. tile_b is stored [n][k] (thread (lx,ly) wrote
        // B[gy0+ly][t*16+lx] into tile_b[ly][lx]), so the contract index is tile_b[ly][k].
        // The old tile_b[k][ly] read the tile transposed -- every GEMM output was a
        // within-16x16-tile scramble of the true product (textenc tap cos 0.007 vs oracle).
        [[unroll]]
        for (uint k = 0; k < 16; k++) {
            sum += tile_a[lx][k] * tile_b[ly][k];
        }
        
        barrier();
    }
    
    if (gx < pc.M && gy < pc.N) {
        C.data[gx * pc.N + gy] = sum;
    }
}
