// readback.slang — Simple GPU-to-GPU copy for readback
// Copies from DEVICE_LOCAL to HOST_VISIBLE buffer
// This works because the shader reads from L2 cache (coherent with shader writes)

[[vk::binding(0)]] StructuredBuffer<float> Input;
[[vk::binding(1)]] RWStructuredBuffer<float> Output;
[[vk::push_constant]] uint count;

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= count) return;
    Output[i] = Input[i];
}
