// h3_test_copy.slang — Simple test: out[i] = x[i]
#version 450
layout(local_size_x = 256) in;
layout(push_constant) uniform PushConstants { uint num_elements; };
layout(set = 0, binding = 0) buffer Input { float x[]; };
layout(set = 0, binding = 1) buffer Output { float out[]; };
void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (gid >= num_elements) return;
    out[gid] = x[gid];
}
