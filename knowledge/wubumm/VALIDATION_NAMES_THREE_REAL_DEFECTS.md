# Validation named three real defects on its first run

`H3_VK_VALIDATE=1` (validation layer + `VK_EXT_debug_utils` messenger + synchronization validation via
`VkValidationFeaturesEXT`) was added default-OFF and run once at `H3_NBLOCKS=1`. It produced **67 messages**.
This is the first VUID-level evidence obtained on this engine, after a whole session of inference.

## 1. Sixteen-bit storage access is used but never enabled  (22 messages)

```
vkCreateShaderModule(): SPIR-V contains a 16-bit OpVariable with StorageBuffer StorageClass,
                        but storageBuffer16BitAccess was not enabled.            (9x)
vkCreateShaderModule(): SPIR-V Capability UniformAndStorageBuffer16BitAccess was declared,
                        but ... VkPhysicalDeviceVulkan11Features::uniformAndStorageBuffer16BitAccess   (5x)
vkCreateShaderModule(): SPIR-V Capability StorageBuffer16BitAccess was declared, but ...   (4x)
vkCreateShaderModule(): SPIR-V contains a 16-bit OpVariable with Uniform Storage Class,
                        but uniformAndStorageBuffer16BitAccess was not enabled.   (4x)
```

The device was created without `VkPhysicalDeviceVulkan11Features::storageBuffer16BitAccess` and
`uniformAndStorageBuffer16BitAccess`. Shaders that carry `f16` data through SSBOs therefore run with
**undefined behaviour**: the driver may read zeros, may read garbage, and the result can vary between runs.
This is the strongest candidate yet for the nondeterministic crash - and it is also a correctness bug in its own
right, independent of any crash.

## 2. Cooperative-matrix shaders are illegal on a Vulkan 1.2 instance  (9 messages)

```
vkCreateComputePipelines(): stage shader contains SPV_KHR_cooperative_matrix which requires SPIR-V 1.6
(Vulkan 1.3). In order to use it with older versions, you need to use
VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT
```

`VkApplicationInfo.apiVersion` is **VK_API_VERSION_1_2** while the device reports **1.4.351**. Every coopmat
shader is used outside the version it was written for.

## 3. Push constant ranges are under-declared  (the remainder)

```
vkCreateComputePipelines(): push constant buffer Block with range [0, 32]
                            outside the VkPushConstantRange of [0, 24]   (also 20, 16, 12)
```

Shaders declare a 32-byte push block; the pipeline layout declares 12-24. Every byte past the declared range is
undefined at dispatch. This is the "push_size must equal the .slang param count or you get silent zeros"
hazard already recorded in the project notes, now confirmed by the driver's own validator.

## What this means

The session's working hypotheses were aimed at the GEMM kernel and at the readback. Validation shifted the
ground: **the engine is feeding shaders a device and layouts that do not match what those shaders declare.**
Fixing these three is not an optimisation - it is making the program well-defined.

Order of work, cheapest and most likely to matter first:

1. Enable the two 16-bit storage features at device creation (`VkPhysicalDeviceVulkan11Features`, or the older
   `VkPhysicalDevice16BitStorageFeatures` with the same two flags). Turing advertises both.
2. Move the instance to `VK_API_VERSION_1_3` (device is 1.4.351, so this is legal and removes the coopmat
   violation entirely; `REQUIRE_FULL_SUBGROUPS` is the fallback if 1.3 turns out to perturb the 1.2 path).
3. Declare the push constant range to cover the largest block any shader declares (32 bytes), instead of the
   per-shader under-declaration.

Re-run with validation after each change, and re-check the T=32 default md5 `a2f7fd129f165975995d1b5f907e9b4e`
after all three, because enabling a feature can legitimately change generated code.
