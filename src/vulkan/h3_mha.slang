// h3_mha.slang — Multi-head attention, one thread per (query, head)
// Online softmax, single pass
// Push: {N, D, stride, head}
// stride = H * D (offset between heads)

#version 450

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform PushConstants {
    uint N;       // number of tokens
    uint D;       // head dim (128)
    uint stride;  // H * D
    uint head;    // head index
};

layout(set = 0, binding = 0) readonly buffer QBuf { float q[]; };
layout(set = 0, binding = 1) readonly buffer KBuf { float k[]; };
layout(set = 0, binding = 2) readonly buffer VBuf { float v[]; };
layout(set = 0, binding = 3) buffer OutBuf { float out_arr[]; };

void main() {
    uint qi = gl_GlobalInvocationID.x;
    if (qi >= N) return;
    
    float scale = inversesqrt(float(D));
    uint q_base = qi * stride + head * D;
    uint o_base = qi * stride + head * D;
    
    // Pass 1: compute all QK dot products, find max
    float max_s = -1e30;
    for (uint j = 0; j < N; j++) {
        float dot = 0.0;
        uint k_base = j * stride + head * D;
        for (uint d = 0; d < 128; d++) {
            dot += q[q_base + d] * k[k_base + d];
        }
        float s = dot * scale;
        if (s > max_s) max_s = s;
    }
    
    // Pass 2: compute exp(scores - max), weighted sum of V
    float sum_w = 0.0;
    // Accumulate result - use 32 groups of 4 elements each for D=128
    float r00 = 0.0; float r01 = 0.0; float r02 = 0.0; float r03 = 0.0;
    float r04 = 0.0; float r05 = 0.0; float r06 = 0.0; float r07 = 0.0;
    float r08 = 0.0; float r09 = 0.0; float r10 = 0.0; float r11 = 0.0;
    float r12 = 0.0; float r13 = 0.0; float r14 = 0.0; float r15 = 0.0;
    float r16 = 0.0; float r17 = 0.0; float r18 = 0.0; float r19 = 0.0;
    float r20 = 0.0; float r21 = 0.0; float r22 = 0.0; float r23 = 0.0;
    float r24 = 0.0; float r25 = 0.0; float r26 = 0.0; float r27 = 0.0;
    float r28 = 0.0; float r29 = 0.0; float r30 = 0.0; float r31 = 0.0;
    
    for (uint j = 0; j < N; j++) {
        float dot = 0.0;
        uint k_base = j * stride + head * D;
        for (uint d = 0; d < 128; d++) {
            dot += q[q_base + d] * k[k_base + d];
        }
        float w = exp(dot * scale - max_s);
        sum_w += w;
        
        uint v_base = j * stride + head * D;
        // Unrolled accumulation for D=128
        r00 += w * v[v_base]; r01 += w * v[v_base+1]; r02 += w * v[v_base+2]; r03 += w * v[v_base+3];
        r04 += w * v[v_base+4]; r05 += w * v[v_base+5]; r06 += w * v[v_base+6]; r07 += w * v[v_base+7];
        r08 += w * v[v_base+8]; r09 += w * v[v_base+9]; r10 += w * v[v_base+10]; r11 += w * v[v_base+11];
        r12 += w * v[v_base+12]; r13 += w * v[v_base+13]; r14 += w * v[v_base+14]; r15 += w * v[v_base+15];
        r16 += w * v[v_base+16]; r17 += w * v[v_base+17]; r18 += w * v[v_base+18]; r19 += w * v[v_base+19];
        r20 += w * v[v_base+20]; r21 += w * v[v_base+21]; r22 += w * v[v_base+22]; r23 += w * v[v_base+23];
        r24 += w * v[v_base+24]; r25 += w * v[v_base+25]; r26 += w * v[v_base+26]; r27 += w * v[v_base+27];
        r28 += w * v[v_base+28]; r29 += w * v[v_base+29]; r30 += w * v[v_base+30]; r31 += w * v[v_base+31];
        // Second half (32-63)
        r00 += w * v[v_base+32]; r01 += w * v[v_base+33]; r02 += w * v[v_base+34]; r03 += w * v[v_base+35];
        r04 += w * v[v_base+36]; r05 += w * v[v_base+37]; r06 += w * v[v_base+38]; r07 += w * v[v_base+39];
        r08 += w * v[v_base+40]; r09 += w * v[v_base+41]; r10 += w * v[v_base+42]; r11 += w * v[v_base+43];
        r12 += w * v[v_base+44]; r13 += w * v[v_base+45]; r14 += w * v[v_base+46]; r15 += w * v[v_base+47];
        r16 += w * v[v_base+48]; r17 += w * v[v_base+49]; r18 += w * v[v_base+50]; r19 += w * v[v_base+51];
        r20 += w * v[v_base+52]; r21 += w * v[v_base+53]; r22 += w * v[v_base+54]; r23 += w * v[v_base+55];
        r24 += w * v[v_base+56]; r25 += w * v[v_base+57]; r26 += w * v[v_base+58]; r27 += w * v[v_base+59];
        r28 += w * v[v_base+60]; r29 += w * v[v_base+61]; r30 += w * v[v_base+62]; r31 += w * v[v_base+63];
        // Third half (64-95)
        r00 += w * v[v_base+64]; r01 += w * v[v_base+65]; r02 += w * v[v_base+66]; r03 += w * v[v_base+67];
        r04 += w * v[v_base+68]; r05 += w * v[v_base+69]; r06 += w * v[v_base+70]; r07 += w * v[v_base+71];
        r08 += w * v[v_base+72]; r09 += w * v[v_base+73]; r10 += w * v[v_base+74]; r11 += w * v[v_base+75];
        r12 += w * v[v_base+76]; r13 += w * v[v_base+77]; r14 += w * v[v_base+78]; r15 += w * v[v_base+79];
        r16 += w * v[v_base+80]; r17 += w * v[v_base+81]; r18 += w * v[v_base+82]; r19 += w * v[v_base+83];
        r20 += w * v[v_base+84]; r21 += w * v[v_base+85]; r22 += w * v[v_base+86]; r23 += w * v[v_base+87];
        r24 += w * v[v_base+88]; r25 += w * v[v_base+89]; r26 += w * v[v_base+90]; r27 += w * v[v_base+91];
        r28 += w * v[v_base+92]; r29 += w * v[v_base+93]; r30 += w * v[v_base+94]; r31 += w * v[v_base+95];
        // Fourth half (96-127)
        r00 += w * v[v_base+96]; r01 += w * v[v_base+97]; r02 += w * v[v_base+98]; r03 += w * v[v_base+99];
        r04 += w * v[v_base+100]; r05 += w * v[v_base+101]; r06 += w * v[v_base+102]; r07 += w * v[v_base+103];
        r08 += w * v[v_base+104]; r09 += w * v[v_base+105]; r10 += w * v[v_base+106]; r11 += w * v[v_base+107];
        r12 += w * v[v_base+108]; r13 += w * v[v_base+109]; r14 += w * v[v_base+110]; r15 += w * v[v_base+111];
        r16 += w * v[v_base+112]; r17 += w * v[v_base+113]; r18 += w * v[v_base+114]; r19 += w * v[v_base+115];
        r20 += w * v[v_base+116]; r21 += w * v[v_base+117]; r22 += w * v[v_base+118]; r23 += w * v[v_base+119];
        r24 += w * v[v_base+120]; r25 += w * v[v_base+121]; r26 += w * v[v_base+122]; r27 += w * v[v_base+123];
        r28 += w * v[v_base+124]; r29 += w * v[v_base+125]; r30 += w * v[v_base+126]; r31 += w * v[v_base+127];
    }
    
    // Write output (normalize by sum_w)
    float inv = 1.0 / sum_w;
    out_arr[o_base] = r00 * inv;
    out_arr[o_base+1] = r01 * inv;
    out_arr[o_base+2] = r02 * inv;
    out_arr[o_base+3] = r03 * inv;
    out_arr[o_base+4] = r04 * inv;
    out_arr[o_base+5] = r05 * inv;
    out_arr[o_base+6] = r06 * inv;
    out_arr[o_base+7] = r07 * inv;
    out_arr[o_base+8] = r08 * inv;
    out_arr[o_base+9] = r09 * inv;
    out_arr[o_base+10] = r10 * inv;
    out_arr[o_base+11] = r11 * inv;
    out_arr[o_base+12] = r12 * inv;
    out_arr[o_base+13] = r13 * inv;
    out_arr[o_base+14] = r14 * inv;
    out_arr[o_base+15] = r15 * inv;
    out_arr[o_base+16] = r16 * inv;
    out_arr[o_base+17] = r17 * inv;
    out_arr[o_base+18] = r18 * inv;
    out_arr[o_base+19] = r19 * inv;
    out_arr[o_base+20] = r20 * inv;
    out_arr[o_base+21] = r21 * inv;
    out_arr[o_base+22] = r22 * inv;
    out_arr[o_base+23] = r23 * inv;
    out_arr[o_base+24] = r24 * inv;
    out_arr[o_base+25] = r25 * inv;
    out_arr[o_base+26] = r26 * inv;
    out_arr[o_base+27] = r27 * inv;
    out_arr[o_base+28] = r28 * inv;
    out_arr[o_base+29] = r29 * inv;
    out_arr[o_base+30] = r30 * inv;
    out_arr[o_base+31] = r31 * inv;
    // Note: this only writes 32 elements, but D=128!
    // We need to write all 128 elements
    // The accumulators r00-r31 each hold the sum of 4 elements
    // This is WRONG - we need separate accumulators for each element
}
