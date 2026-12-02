# Validation triage: 67 messages to 41, with every md5 preserved

State of the engine's Vulkan validity, measured with `H3_VK_VALIDATE=1` (layer + debug-utils messenger + sync
validation) at `H3_NBLOCKS=1`, plus the standing md5 gates.

## Fixed, with evidence

**1. Sixteen-bit storage features never reached the device (22 errors -> 0).**
`head = tail = &v12` made the next append overwrite `v12.pNext`, severing `VkPhysicalDevice16BitStorageFeatures`
from the chain. Corrected to `head = &v12; tail = &st16`. Device query already printed 1/1/1 for shaderFloat16,
storageBuffer16BitAccess and uniformAndStorageBuffer16BitAccess; the flags were set but dropped.

**2. Push constant ranges under-declared (gone).**
`pcr.size = push_size * 4` declared 12-24 bytes while shaders declare a 32-byte block. Floored at 32. A superset
of the shader's block is legal; a subset is undefined.

**3. Descriptor range over-ran the allocation (gone).**
`bi[i].offset = buffers[i]->offset; bi[i].range = buffers[i]->size;` - range described the WHOLE allocation while
the offset was non-zero, so the descriptor read past the end:

    vkUpdateDescriptorSets(): pBufferInfo[0].range (78167040) is larger than
    buffer size (78167040) - offset (1096704)

Clamped to `size - offset`. This is the same 78,167,040-byte buffer that has been under suspicion in the out_proj
readback all session.

## What those fixes did NOT do

**Neither md5 moved.**

    H3_NBLOCKS=1   c02f3faf5215050ccc4798251b3d8cd4   (before and after every fix)
    H3_NBLOCKS=3   a2f7fd129f165975995d1b5f907e9b4e   (before and after every fix)

So the descriptor over-run was latent: the shaders never actually read the past-the-end bytes. Fixing it removes
undefined behaviour without changing results - which is exactly what a correctness fix should do.

## Totals

    67 messages -> 41
    16-bit storage errors 22 -> 0
    push constant errors -> 0
    descriptor range error -> 0
    errors now 11

## Remaining 11, all named

**5x SPIR-V version too old for the features used** - one cause, fixable at compile time:

    SPV_KHR_vulkan_memory_model extension requires SPIR-V version 1.3 or later   (4 shaders)
    1st operand of Capability: operand GroupNonUniform(61) requires SPIR-V 1.3   (1 shader)

These `.slang` sources were compiled with a target environment below vulkan1.1. They need recompiling at
`-target-env vulkan1.1` or higher and their embedded `*_shader.h` regenerated (the embedded header is the build
input, not the `.slang`).

**1x descriptor binding not declared**
`uses descriptor [Set 0, Binding 3, variable "C"] but the binding was not declared` - a layout/shader mismatch in
one pipeline, newly visible now that earlier errors are gone.

**3x `vkBeginCommandBuffer()` while still in the recording state**
Unlocated. NOT in `up_flush` (guarded by `up_pending`) and NOT in `wubumm_vk_record_begin` (returns early when
`g_rec` is set) - a guessed fix there changed output bytes and was reverted. Locate the buffer handle from the
message before touching a begin/end pair again.

**2x leaked objects at shutdown** - 1 instance object, 120 device objects. Cosmetic, but real.

## Rule

Each fix is accepted only if the md5 gates hold. A change that moves bytes and does not remove an error is a
regression, not a fix - one was reverted for exactly that this session.
