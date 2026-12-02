# Research Loop 3: host-to-device transfer engineering for a 20 GB weight stream

Rig: Windows 11, RTX 2080 SUPER (8 GB, BAR1 256 MiB), PCIe 3.0 x16 (link confirmed at gen 3, width 16 via nvidia-smi), 64 GB RAM, Vulkan 1.4 loader, NVIDIA driver exposing `VK_EXT_external_memory_host`.

Starting point handed to this loop: 50 blocks x 385 MiB of INT8 weights per step, 68 ms per block, 5.7 GB/s, staging buffer written by memcpy then `vkCmdCopyBuffer`, dedicated copy queue family, host-import path previously produced wrong bytes and was disabled.

Method: five passes, each ending in a verdict and a rule the engine can implement. Evidence rungs are marked. Rung 2 is vendor or third-party documentation/measurement; rung 3 is a differential measurement taken on this exact rig today, with the harness described in the appendix. Every number below labelled "measured" is rung 3.

Headline result before the passes: **5.7 GB/s is not the link. It is two 13 GB/s hops executed in series.** A single 385 MiB staging-to-VRAM copy on this rig runs at 13.1 GB/s (30.8 ms); a cached-memory memcpy into the staging buffer runs at 12.8 GB/s (31.5 ms); the engine's serial pair measured 69.5 ms, which reproduces the reported 68 ms. The realistic floor for the current two-hop design is about 62 ms per block, and the floor for a correct one-hop import is 30.8 ms per block, both measured, not extrapolated.

| Path | GB/s | ms per 385 MiB block | Evidence |
|---|---|---|---|
| memcpy into coherent/WC staging | 12.81 | 31.5 | measured, rung 3 |
| memcpy into HOST_CACHED staging | 10.69 | 37.7 | measured, rung 3 |
| memcpy + copy, serial (today) | 5.81 | 69.5 | measured, rung 3 |
| copy on graphics queue | 10.06 | 40.1 | measured, rung 3 |
| copy on dedicated transfer queue, 1 region | 13.12 | 30.8 | measured, rung 3 |
| copy on transfer queue, 60 regions in 1 command | 13.13 | 30.7 | measured, rung 3 |
| copy on transfer queue, 60 commands in 1 submit | 13.12 | 30.8 | measured, rung 3 |
| 16 MiB chunks, one submit+fence each | 6.76 | 59.7 | measured, rung 3 |
| 2 transfer queues splitting one block | 13.20 | 30.6 | measured, rung 3 |
| imported VirtualAlloc buffer, no memcpy | 13.13 | 30.8 | measured, rung 3 |
| 3-slot threaded ring (memcpy thread + CE) | 7.43 | 54.3 | measured, rung 3 |

---

## Hop 1: What is the real host-to-device ceiling on PCIe 3.0 x16, and which host memory type belongs in the staging buffer: persistently mapped coherent, write-combined, or a staging copy?

LOCATE: PCIe 3.0 is 8 GT/s per lane with 128b/130b encoding, so an x16 link carries 15.75 GB/s per direction before TLP overhead (https://en.wikipedia.org/wiki/PCI_Express). Vulkan defines the three host memory behaviours in `VkMemoryPropertyFlagBits`: `HOST_COHERENT` means `vkFlushMappedMemoryRanges`/`vkInvalidateMappedMemoryRanges` are not needed, `HOST_CACHED` means the memory is cached on the host, and the spec states plainly that "host memory read accesses to uncached memory are slower than to cached memory, however uncached memory is always host coherent" (https://docs.vulkan.org/spec/latest/chapters/memory.html#VkMemoryPropertyFlagBits). NVIDIA's guidance is the same shape: host-visible video memory can be written directly from the CPU, but "CPU writes to such memory may be slower compared to normal memory. CPU reads are significantly slower", and BAR1 traffic should be checked in Nsight Systems (https://developer.nvidia.com/blog/vulkan-dos-donts/).

AGAINST: The widely repeated figure that gen3 x16 tops out near 6.5 GB/s is real but conditional: it is what you measure through pageable memory, through small transfers, or on a chipset-attached or bifurcated slot. A published pinned-vs-pageable sweep on gen3 hardware shows 12.1 GB/s page-locked against 5.0-5.4 GB/s pageable for the same buffers (https://www.telesens.co/2019/02/16/efficient-data-transfer-from-paged-memory-to-gpu-using-multi-threading/), and an NVIDIA forum thread reports 11.5-12.0 GB/s pinned host-to-device on Windows with gen3 x16 (https://forums.developer.nvidia.com/t/the-change-of-speed-when-copying-data-between-host-and-device/176003). So a 5.7 GB/s reading is evidence about the *source path*, not about the slot.

FOR: Measured on this rig, one `vkCmdCopyBuffer` of 385 MiB from a coherent host-visible buffer to device-local memory on the dedicated transfer queue: 30.8 ms, 13.12 GB/s, which is 83 percent of the 15.75 GB/s encoding ceiling and above every published pinned number found. The same copy issued on the graphics queue: 40.1 ms, 10.06 GB/s. The memcpy feeding the staging buffer: 31.5 ms into the uncached coherent type (12.81 GB/s) and 37.7 ms into the `HOST_CACHED` type (10.69 GB/s). The copy engine's read rate is identical from either source type (13.09 vs 13.12 GB/s), so caching only helps the CPU side, and only when the CPU reads.

On the three memory kinds: a persistently mapped coherent buffer is the right *source* for the copy engine and needs no flush, but a CPU read from it is the slow case the spec warns about; write-combined behaviour is what makes the 12.8 GB/s memcpy possible despite the memory being uncached, because the stores stream and never read back; a staging copy is not a memory type at all, it is a second full pass over 385 MiB, and that pass is exactly what turns 30.8 ms into 69.5 ms.

DECIDE: CLOSED, rung 3. 13.1 GB/s is the working ceiling on this machine. The engine's 5.7 GB/s is the sum of a 31.5 ms memcpy and a 30.8 ms DMA plus about 7 ms of submit and fence overhead per block. Staging is only justified when the source cannot be pinned or imported.

RULE: Measure the link, never the block loop: one 385 MiB single-region copy, transfer queue, fence, five iterations, best-of. Treat any per-block figure at or below 7 GB/s as a second hop or a sync stall until proven otherwise. Use `HOST_VISIBLE | HOST_COHERENT` without `HOST_CACHED` for a write-only staging ring; use `HOST_CACHED` only if the CPU must read the buffer back (readback, verification, debugging).

---

## Hop 2: Does a dedicated transfer queue actually help when the copy engine is the same DMA hardware?

LOCATE: AMD's RDNA performance guide states that copy queues "map to special DMA engines on the GPU that were designed for maximizing transfers across the PCIe bus", that they should be used to move memory over PCIe, and that this is "marginally faster than the other queues" while also allowing graphics and compute to run without waiting (https://gpuopen.com/learn/rdna-performance-guide/). AMD's Vulkan lessons-learned deck is blunter: the copy queue is "low-latency, low-speed, but it's separate hardware ... For PCIe, it is the fastest way to transfer data" (https://gpuopen.com/download/d3d12_vulkan_lessons_learned.pdf). Vulkan exposes the split through queue families, where a family can report `VK_QUEUE_TRANSFER_BIT` without graphics or compute (https://docs.vulkan.org/spec/latest/chapters/devsandqueues.html#VkQueueFlagBits).

AGAINST: A queue is a submission channel, not extra wire. If the block is the only work in flight, a dedicated queue cannot create bandwidth, and the "separate hardware" argument only pays when something else is using the SMs. Worse, the marketing phrasing invites the wrong inference: that N transfer queues give N times the upload rate. On this device the transfer family reports two queues, which is exactly the configuration that would tempt a "parallelise the block" design.

FOR: Measured, best of five, same 385 MiB buffer, same single region: graphics queue 40.1 ms (10.06 GB/s) versus dedicated transfer queue 30.8 ms (13.10 GB/s), a 30 percent gain from the queue alone, consistent with AMD's "marginally faster" being an understatement when the graphics queue is otherwise idle. Splitting the block across the family's two queues (two halves, two fences, submitted back to back) produced 30.6 ms (13.20 GB/s), a 0.8 percent difference that is inside run-to-run noise. Two queues, one DMA engine's worth of throughput.

DECIDE: CLOSED, rung 3. The dedicated queue is worth 30 percent and must be used; a second queue from the same family is worth nothing for aggregate bandwidth. The queue's real value is that its 30.8 ms can run concurrently with compute on another family, which is a scheduling question, not a bandwidth question.

RULE: One transfer queue, one submit per block, no fan-out across queues. Budget the win as overlap, not as throughput: if and only if a block's compute time exceeds 31 ms does the transfer become free, and then the design goal is a depth-2 or depth-3 ring rather than a faster copy.

---

## Hop 3: Host-imported memory: what does `VK_EXT_external_memory_host` require, what alignment applies, and why did a page-cached file mapping produce wrong bytes?

LOCATE: `VK_EXT_external_memory_host` imports host allocations through `VkImportMemoryHostPointerInfoEXT` with `VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT`, after asking `vkGetMemoryHostPointerPropertiesEXT` which memory types will accept the pointer. The extension's own issue list fixes the constraints: `vkMapMemory` is not required to return the same address that was imported, "both the address and the size have to be an integer multiple of `minImportedHostPointerAlignment`", the host allocation must outlive the import, and importing the same allocation twice into one physical device is not guaranteed and "may result in undefined behavior" because "some platforms do not allow locking the same physical pages for device access multiple times" (https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_external_memory_host.html). The specification adds the clause that decides this hop: "Applications must also not access host memory which is mapped to the same physical memory as `pHostPointer`, but mapped to a different host pointer while the `VkDeviceMemory` handle is valid" (https://docs.vulkan.org/spec/latest/chapters/memory.html#memory-external-host).

AGAINST: The appeal is obvious and was presumably why the path was tried: the 20 GB file is already in RAM, so importing it removes an entire 385 MiB memcpy per block, worth about 31 ms. Nothing in the extension forbids a file-backed pointer by name, and `vkGetMemoryHostPointerPropertiesEXT` will happily report usable memory type bits for one, which reads as permission.

FOR: Measured on this rig. `minImportedHostPointerAlignment` is 4096. A 385 MiB `VirtualAlloc(MEM_COMMIT)` buffer imports cleanly, reads back byte-identical through a device round trip, and copies at 13.13 GB/s (30.8 ms) with no memcpy at all, so the one-hop architecture is real and fast. A 64 MiB `MapViewOfFile` view of a page-cached file reports `memoryTypeBits 0x18`, which looks importable, and then `vkAllocateMemory` fails with -2, `VK_ERROR_OUT_OF_HOST_MEMORY`, not the `VK_ERROR_INVALID_EXTERNAL_HANDLE` the spec reserves for platform refusal. That misleading code is the correctness trap: an unchecked or mis-branched result leaves the caller holding a failed import while the rest of the loader continues, and the bytes that reach the GPU come from whatever allocation was bound instead.

The stale-data mechanism is documented independently of Vulkan. A file mapping is disk-backed: "when the system swaps out pages of the file mapping object, any changes made to the file mapping object are written to the file. When the pages of the file mapping object are swapped back in, they are restored from the file" (https://learn.microsoft.com/en-us/windows/win32/memory/file-mapping). An import pins physical pages at one instant; the section can be written back and its pages replaced afterwards. The import keeps pointing at the old physical pages, so the GPU reads bytes that the file no longer contains, with no error anywhere. Reading the same file through a second view or through `ReadFile` while the import is alive is the exact aliasing the spec forbids, and it is also the only way a loader can notice the problem, which is why it is usually noticed as a parity failure rather than as a crash.

DECIDE: CLOSED, rung 3 plus spec text. File-backed, page-cached mappings are not a legal or correct import source: the driver refuses them here (with the wrong error code), and the aliasing rule makes the design unsound even where a driver accepts it. `VirtualAlloc`-backed, committed, single-view memory is legal, correct, and reaches the same 13.1 GB/s as a staging copy while removing the memcpy.

RULE: Import only `VirtualAlloc(MEM_COMMIT)` memory, aligned to `minImportedHostPointerAlignment` (4096 here; query it, do not hardcode). One import per ring slot, one view, never a second mapping of the same pages, never a file view. Treat any failure of `vkAllocateMemory` on an import as "this pointer type is unsupported": do not retry, do not fall through to a bound-but-uninitialized memory object, and log the `VkResult`. `VirtualLock` is not the mechanism: locking 385 MiB failed here with error 1453, `ERROR_WORKING_SET_QUOTA`, while the import still succeeded, so the driver pins on import and the application cannot rely on its own lock as a proxy for correctness.

---

## Hop 4: For a 385 MiB block, how many `VkBufferCopy` regions, what alignment, what chunk size, and does one big copy beat many small ones?

LOCATE: `VkBufferCopy` carries only `srcOffset`, `dstOffset` and `size`; the only valid-usage constraint on the structure is that `size` be greater than zero (https://docs.vulkan.org/refpages/latest/refpages/source/VkBufferCopy.html), and the copy chapter notes that "all copy commands are treated as transfer operations" for barrier purposes (https://docs.vulkan.org/spec/latest/chapters/copies.html). There is no offset-alignment requirement for buffer-to-buffer copies in Vulkan, unlike image copies, whose granularity comes from `minImageTransferGranularity`. Both vendors converge on the same cost model for submission rather than region count: NVIDIA says to minimise queue submissions because "each `vkQueueSubmit()` has a significant performance cost on CPU" (https://developer.nvidia.com/blog/vulkan-dos-donts/), and AMD says to minimise submissions because "each submit has a CPU and GPU cost associated with it" (https://gpuopen.com/learn/rdna-performance-guide/).

AGAINST: The folklore that many regions are slow is only half true and points at the wrong fix. A single command carrying many regions becomes one DMA packet chain, so region count per se is nearly free, while splitting work across submissions to "pipeline" it buys latency and pays a fixed cost per submit. On Windows that fixed cost is not the tens of microseconds one expects from a Linux measurement.

FOR: Measured: one region, 30.8 ms; sixty regions in one command, 30.7 ms; sixty separate `vkCmdCopyBuffer` calls inside one command buffer, 30.8 ms. All three are indistinguishable, which retires the "split the block" instinct. The cost is in the submission and the wait: 24 chunks of 16 MiB with one submit and one fence each took 2.49 ms per chunk against 1.22 ms of pure copy time, so roughly 1.27 ms is spent per submit-and-wait on this platform, and the same 385 MiB took 59.7 ms instead of 30.8 ms. That 1.27 ms is the real granularity limit, and it is why a chunked design can be twice as slow as one big copy while moving exactly the same bytes.

DECIDE: CLOSED, rung 3. One region, one command, one submit, one fence per block. The chunk size that matters is the ring slot, not the copy region, and its lower bound is set by the 1.27 ms submission cost rather than by any Vulkan alignment rule.

RULE: Copy each block as a single region at offset 0 into a slot-aligned destination, one submit, and either a fence per block or a timeline semaphore with a depth-3 ring. Size slots so fixed cost stays under about 2 percent: 2 x 1.27 ms x 13 GB/s is about 33 MB absolute minimum, so use 96-128 MiB slots and never sync inside a block. Align slots to 4096 bytes so the same buffers can be filled by `ReadFile` with `FILE_FLAG_NO_BUFFERING`, which requires sector-aligned offsets and lengths.

---

## Hop 5: What does WDDM do with residency and eviction, and why do repeated reads of a 20 GB mmap fall back to 2.4 GB/s?

LOCATE: Under WDDM 2.0 and later, residency is an explicit per-device list managed by VidMm, processes are assigned residency budgets, and "GPU access to allocations that aren't resident is illegal and will result in the device removed for the application that generated the error" (https://learn.microsoft.com/en-us/windows-hardware/drivers/display/driver-residency-in-wddm-2-0). VidMm is the component inside Dxgkrnl that allocates, evicts and pages memory for both the kernel and user-mode driver (https://learn.microsoft.com/en-us/windows-hardware/drivers/display/video-memory-management-and-gpu-scheduling). NVIDIA's Vulkan guidance describes the consequence from the application side: when memory is over-committed on Windows, "the OS memory manager may move allocations from video memory to system memory" and "may temporarily suspend a process from the GPU runlist in order to page out its allocations", and there is no equivalent manager doing this on Linux (https://developer.nvidia.com/blog/vulkan-dos-donts/). For the host side, `PrefetchVirtualMemory` exists precisely because mapped ranges are not reliably resident: prefetched memory "is not added to the target process' working set; it is cached in physical memory", and the call is "subject to usual physical memory constraints where it can completely or partially fail under low-memory conditions" (https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-prefetchvirtualmemory).

AGAINST: 64 GB of RAM against a 20 GB file makes residency look guaranteed, and on a quiet machine the second pass really is RAM-speed. The failure is therefore easy to attribute to Vulkan, or to the copy engine, or to "PCIe being slow", none of which is true. It is also easy to mis-fix: calling `PrefetchVirtualMemory` on the next block is a hint that can fail silently under pressure, and `VirtualLock` on hundreds of megabytes fails outright (measured: error 1453 on 385 MiB) unless the process working-set quota is raised first.

FOR: The arithmetic identifies the source. 2.4 GB/s is the sequential read rate of a PCIe 3.0 x4 NVMe device, not a DRAM rate and not a PCIe rate; a SATA device could not reach it. Page-fault-driven access to a mapped file tops out far lower, around 1-1.5 GB/s, because every 4 KiB fault costs microseconds of CPU, so 2.4 GB/s means the kernel is already issuing large readahead I/O, that is, the data is coming off the disk. Against that, the same 385 MiB block moves at 13.1 GB/s (30.8 ms) once it is in RAM, so any block time above roughly 35 ms is the source path and not the link. Clean mapped pages sit on the standby list and are the first thing reclaimed when the loader's own staging ring, the 20 GB file's active window, and the rest of the process compete; a 20 GB section is a claim on the file, not a reservation of physical memory.

DECIDE: OPEN, owner loader, gate a cold-pass timing run. The 2.4 GB/s path is a residency and ownership problem, and it cannot be fixed inside Vulkan: no memory type, queue or copy size recovers bandwidth that the source never delivered.

RULE: Stop reading weights through a 20 GB mapping the engine does not control. Own a ring of three `VirtualAlloc` slots of 96-128 MiB, fill them with `ReadFile` using `FILE_FLAG_SEQUENTIAL_SCAN` (add `FILE_FLAG_NO_BUFFERING` only when the data is cold and slots are 4096-aligned), keep a prefetch depth of two blocks ahead of the copy engine, and import the slots per Hop 3 so the CE reads them directly. Never treat `PrefetchVirtualMemory` or `VirtualLock` as a guarantee; measure the cold pass and the warm pass separately, because only the warm number describes the Vulkan path.

---

## Floor, and the order of work

Arithmetic for one 50-block pass of 20 GB, using measured rates only:

- Today, serial two-hop: 50 x 69.5 ms = 3.48 s per pass, 5.8 GB/s.
- Two-hop, perfectly pipelined but still copying: bounded by the slower hop, 31.5 ms, so 1.58 s; measured attempts reached only 45.8 ms (single-threaded 2-slot) and 54.3 ms (3-slot threaded), because the memcpy and the copy engine contend for the same DRAM.
- One-hop import, no memcpy: 50 x 30.8 ms = 1.54 s per pass, 13.1 GB/s, measured end to end including the import.
- Link ceiling: 15.75 GB/s raw, 13.1 GB/s achieved, so the remaining headroom inside the copy path is about 17 percent and is not reachable by tuning submission.

That is the honest answer to "what is the floor": **30.8 ms per block, 1.54 s per 20 GB pass, 13.1 GB/s, and no configuration on this hardware goes materially below it.** The 2.2x between today and the floor comes from deleting a hop, not from making the hop faster.

Order of work, highest value first:

1. Replace the 20 GB mapping read with an owned slot ring plus `ReadFile` (Hop 5). Without this, every other change is measured against a source that varies between 2.4 and 13 GB/s.
2. Import the slots with `VK_EXT_external_memory_host` on `VirtualAlloc` memory and delete the memcpy (Hop 3). 69.5 ms becomes 30.8 ms. This is the single largest step and it is already proven on this rig.
3. Keep exactly one dedicated transfer queue and one submit per block (Hops 2 and 4). Do not fan out; do not chunk with fences.
4. Only then pipeline against compute: depth-3 ring, timeline semaphore, transfer hidden if compute per block exceeds 31 ms.
5. If 1.54 s per pass is still too slow, the remaining lever is bytes, not bandwidth: 4-bit weights or keeping hot blocks resident halve or quarter the stream, while no transfer engineering can beat 15.75 GB/s of wire.

## Appendix: how the numbers were produced

Three C11 probes, compiled with `gcc -O2 -std=c11 vk_bwtest.c -o vk_bwtest.exe -lvulkan-1` (the same line for each probe, linking `-lvulkan-1` from MSYS2 mingw64, not `-lvulkan`), run on the rig described at the top. Sources are in the Hermes scratch directory: `vk_bwtest.c` (memcpy, one region, 60 regions, 60 commands, 2-slot pipeline), `vk_bwtest2.c` (serial memcpy+DMA, HOST_CACHED staging, 16 MiB chunking with per-chunk fences, 3-slot threaded ring), `vk_bwtest3.c` (graphics queue versus transfer queue, two-queue split), `vk_import_probe.c` (import of VirtualAlloc versus MapViewOfFile, byte comparison after a device round trip), `vk_import_bw.c` (385 MiB import and one-hop timing). Each timing is best-of-five after one warm-up iteration, 385 MiB per block, fence per submission, `QueryPerformanceCounter` around submit plus wait. The reported 68 ms field figure reproduced at 69.5 ms with the serial probe, which is what licenses treating the decomposition as valid.

Second-rung numbers used above, and what they are worth: AMD's copy-queue claims are directionally right but the "marginally faster" wording understates a 30 percent gap on an idle graphics queue; NVIDIA's pinned-transfer forum numbers (11.5-12.0 GB/s on gen3 x16 Windows) bracket the 13.1 GB/s measured here and confirm the link is behaving normally; the Telesens pageable-versus-pinned sweep explains the 5.0-5.4 GB/s class of readings without invoking hardware limits. None of these were promoted into local targets without a measurement on this rig.
