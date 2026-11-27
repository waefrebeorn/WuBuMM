// test_dispatch.slang — Test that gid.x is correctly passed
// Dispatch: (N, 1, 1) workgroups, 1 thread each
// Push: {N}
// Binding 0: output [N] float

[[vk::binding(0)]] RWStructuredBuffer<float> output;
[[vk::push_constant]] uint params[1];

[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    uint N = params[0];
    uint idx = gid.x;
    if (idx >= N) return;
    output[idx] = (float)idx;
}
