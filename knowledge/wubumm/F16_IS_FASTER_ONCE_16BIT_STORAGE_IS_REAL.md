# f16 is faster - once the 16-bit storage features actually reach the device

## The one-line bug that hid it

`wubumm_vk2_create()` built the device pNext chain like this:

    v12.pNext = &st16;      /* st16 = VkPhysicalDevice16BitStorageFeatures */
    head = tail = &v12;     /* WRONG: tail must be st16 */

The next append (`((VkBaseOutStructure*)tail)->pNext = &cm_feat`) wrote to **`v12.pNext`**, overwriting the
pointer to `st16`. So `VkPhysicalDevice16BitStorageFeatures` was **severed from the chain** and never reached
`vkCreateDevice`, even though `st16.storageBuffer16BitAccess` and `uniformAndStorageBuffer16BitAccess` were set
to `VK_TRUE`, and even though the device query printed `1` for every one of the three flags.

Fixed by `head = &v12; tail = &st16;`.

Effect on validation, same binary otherwise, `H3_NBLOCKS=1`:

| | before | after |
|---|---|---|
| total validation messages | 67 | **42** |
| `[ERROR]` messages | 12+ | **12** |
| 16-bit-storage errors | **22** | **0** |

Output bytes did not change: md5 `c02f3faf5215050ccc4798251b3d8cd4` at NBLOCKS=1 before and after.

## The measurement the user asked for

Same geometry, `H3_NBLOCKS=3`, `H3_TIMING=1`, one run each, nothing else changed:

| path | composed time | md5 |
|---|---|---|
| default | **24,155.3 ms** | `a2f7fd129f165975995d1b5f907e9b4e` |
| `H3_VK_F16=1` | **23,564.3 ms** | `a2f7fd129f165975995d1b5f907e9b4e` |

**f16 is 591.0 ms faster = 2.45 %, with identical output bytes.**

This retracts the earlier project note that `H3_VK_F16` costs ~1,176 MB VRAM "for no measured gain". That
measurement was taken while the 16-bit storage features were not enabled, i.e. while the f16 shaders were
running undefined behaviour - so it was never an f16-vs-f32 comparison at all. At NBLOCKS=3 the f16 path
reports 441 MB of f16 weights in VRAM.

## What validation still says (12 errors, next targets)

- **3x `vkBeginCommandBuffer(): Cannot be called while it is still in the recording state`** - a command
  buffer is begun twice without an intervening end. This is real API misuse and a strong candidate for the
  crash whose position moves between runs.
- **1x `vkUpdateDescriptorSets(): pBufferInfo[0].range (78167040) is larger than buffer size (78167040) -
  offset (10...)`** - the range equals the buffer size but offset is non-zero, so the range runs off the end.
  This is the same 78,167,040-byte buffer that has been under suspicion in the out_proj readback.
- 5x `vkCreateShaderModule(): spirv-val produced an error` - shader modules that fail SPIR-V validation.
- 1x leaked instance object at shutdown (cosmetic, but it is a real leak).

## Rule going forward

Measure speed with the features the shaders actually declare turned ON. A benchmark run on undefined behaviour
is not a benchmark - it measures the driver's fallback, not the code path being compared.
