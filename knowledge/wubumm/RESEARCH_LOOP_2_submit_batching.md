# Research loop 2 — command submission and weight transfer in mature GPU inference engines

Scope: what llama.cpp's Vulkan backend does instead of one `vkQueueSubmit` plus fence wait per dispatch, and which of those mechanisms transfer to WuBuMM on an 8 GB RTX 2080 SUPER. Baseline under study, from the task briefing and not re-measured here: 385 MB of INT8 weights uploaded per block in 68 ms, 19 ms INT8-to-f32 dequantisation, and 250 ms of submit plus fence-wait overhead across 31 submit/wait pairs per block. Two derived figures follow from those: 385 MB in 68 ms is about 5.7 GB/s effective upload, and 250 ms over 31 pairs is about 8.1 ms per pair — three orders of magnitude above a `vkQueueSubmit` call, which is the first clue that the cost is the wait, not the submission.

Evidence ladder: a comment in source is a rung-1 claim, a number in a PR body is a rung-2 claim tied to that author's GPU, and only the `vulkaninfo` survey in Hop 3 was produced on this machine. Numbers are quoted with the hardware they were measured on; none of the third-party figures were reproduced here.

## Hop 1: how many vkQueueSubmit calls does llama.cpp issue per graph node and per token, and what did batching buy?

LOCATE: `ggml_backend_vk_graph_compute` records nodes into one command buffer and closes it on a work threshold, not per node. `max_nodes_per_submit` defaults to 100 and is overridable with `GGML_VK_MAX_NODES_PER_SUBMIT` (`ggml-vulkan.cpp` L5053-L5057, https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/ggml-vulkan.cpp). The second bound is a flop budget: `flops_per_submit = last_total_flops / 40`, clamped to between 100 MFLOP and a 200 GFLOP cap that is scaled down on weak AMD parts (L16282-L16302); the submit condition is `submitted_nodes >= max_nodes_per_submit || batch_flops >= flops_per_submit || last node || almost_ready` (L16616). `ggml_vk_submit` then packs every pending sequence into a single `queue.submit(submit_infos, fence)` call (L1038), so one `vkQueueSubmit` carries N command buffers.

AGAINST: this is not "one submit per token". On a 12,970-node decode graph the default 100-node cadence produced about 130 submits per token, and the author measured roughly 17 ms per token in dispatch and barrier overhead against 4.02 ms of actual dense mat-vec work (https://traversannan.com/posts/inkling-2-mini-7900xt-vulkan-hill-climb/). Batching is also not monotone: issue #21724 reports `vkQueueSubmit` batches of 100 nodes triggering a GPU job timeout and DeviceLost on AMD gfx90c, with `nodes=1` fixing the crash and running about 3% faster at 512x512 (https://github.com/ggml-org/llama.cpp/issues/21724). Raising the node cap from 100 to 400 on an RX 6900 XT bought only 1.5 to 2% (91.7 to 93.2 t/s, https://github.com/ggml-org/llama.cpp/discussions/33057), so the win saturates.

FOR: the measured wins are real but modest and CPU-side. PR #10499 cut dry-run time from 122 to 84 microseconds, time-to-first-submit from 238 to 130 microseconds, and GPU idle from 0.35 ms to 0.21 ms out of 10 ms of GPU time, about 1% (up to 3% on one model) on an RTX 4070 with a Haswell-era CPU (https://github.com/ggml-org/llama.cpp/pull/10499). The pathological case is documented in a fork: roughly 1,500 `vkQueueSubmit` calls per token for a 64-layer model on two GPUs left the GPUs idle about 40% of the time, and collapsing to one submit per subgraph took tg128 from 32.2 to 49.7 t/s on 2x RTX 4090 (https://github.com/benjigill/llama.cpp/pull/29, fork, not upstream).

DECIDE: CLOSED. llama.cpp submits per recorded chunk, never per node, and sizes the chunk to overlap CPU command-buffer recording with GPU execution. That heuristic exists because its recording cost is comparable to its execution time (about 1.6 ms of CPU against 10 ms of GPU in #10499). WuBuMM records 31 dispatches in tens of microseconds, so the ratio is inverted: the correct target is one submit per block, not llama.cpp's 100-node cadence. Copying the `last_total_flops / 40` formula naively would cut a single block into about 40 submissions by construction.

RULE: one primary command buffer per block, one `vkQueueSubmit`, one wait at the end of the block. Keep the chunk threshold as a runtime knob, log submits per block, and treat any submit count above one per block as a defect to explain rather than a tuning parameter.

## Hop 2: do persistent descriptor sets and descriptor indexing beat per-dispatch allocation and update, and by how much?

LOCATE: llama.cpp allocates descriptor sets in bulk from pools that grow by 50% and only ever appends (`ggml_pipeline_allocate_descriptor_sets`, L902-L948, same file). Each dispatch takes the next set from a ring whose cursor resets per graph, compares the requested buffer/offset/range list against the last list written to that set, and skips `vkUpdateDescriptorSets` when they match (`ggml_vk_dispatch_pipeline`, https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/ggml-vulkan-common.h L306-L343). The set layout is a fixed array of `NUM_DESCRIPTOR_BINDINGS` storage buffers with every binding flag empty (L5733-L5740), which is to say no update-after-bind and no partially bound arrays.

AGAINST: the headline numbers are not native-driver numbers. PR #29280 claims +38.8% decode on a short prompt, +20.1% on a long prompt and +32.3% on a long prompt with graph replay off, all measured on a layered Vulkan implementation, and the author states that on MoltenVK there was minimal to no benefit (https://github.com/ggml-org/llama.cpp/pull/29280). The response from maintainer Jeff Bolz (NVIDIA) on the same PR was "Where is the 20-39% benefit? I don't expect any gains from this change and I think it is just a risk for bugs." Descriptor indexing, the bindless answer, is not used at all: the layout has no unbounded arrays, so ggml does not demonstrate it as a win either.

FOR: the structure still removes the two operations that can stall a hot path. `vkAllocateDescriptorSets` never appears per dispatch, and the per-dispatch cost collapses to a counter increment plus a comparison over the binding list. The PR also documents the correctness trap and its fix: a cache keyed on `VkBuffer` handles alone is unsafe because a destroyed buffer's handle can be reused, so the device counts buffer destroys and drops all cached bindings when the count moves; without that guard `test-backend-ops` failed 63 IM2COL_3D cases and crashed in TOP_K, with it 18,933 of 18,933 passed.

DECIDE: CLOSED for the structure — pool, ring index, skip identical writes, invalidate on buffer destruction. UNVERIFIED for the magnitude on native NVIDIA Windows, where the upside may be near zero. DECIDED NEGATIVE for descriptor indexing on this workload: 31 fixed buffers per dispatch do not need an indexable array, and adding one buys nothing but validation surface.

RULE: allocate all descriptor sets at init as `dispatches_per_block x frames_in_flight`, index them with a counter reset at command-buffer begin, keep the last-written binding list per set, and expose a disable flag so the change can be A/B tested on this rig instead of trusted from a translation-layer benchmark.

## Hop 3: does a dedicated transfer queue with async compute and semaphore chaining pay off for weight movement, and when does it not?

LOCATE: queue families are chosen to avoid the compute family for transfers — `ggml_vk_find_queue_family_index` prefers a family with the transfer bit and without the compute and graphics bits (L1043-L1080), and a dedicated transfer queue is created for AMD discrete non-GCN parts (L5758-L5766). Chaining is explicit: `ggml_vk_get_compute_ctx` appends the transfer timeline semaphore as a wait when transfer work is outstanding (L6739-L6742), `ggml_vk_submit_transfer_ctx` increments the timeline value, attaches it to the last submission and submits without a fence (L6773-L6776), and `ggml_vk_synchronize` submits an empty wait on the compute queue that signals the fence (L15368-L15387). `VkSubmitInfo2` is the API-level form of the same idea, with per-semaphore stage masks inside `VkSemaphoreSubmitInfo` (https://docs.vulkan.org/refpages/latest/refpages/source/VkSubmitInfo2.html).

AGAINST: the PR that added this is candid that the win was not the dedicated queue. The dedicated transfer queue is not exposed by the Linux AMD driver by default, so it was not being used; the gain came from using any second queue, it helps on RDNA4 but not on GCN and not on NVIDIA (https://github.com/ggml-org/llama.cpp/pull/19976), and on UMA devices the extra queue synchronisation costs more than it saves, which is why preferring the transfer queue there was later dropped (https://github.com/ggml-org/llama.cpp/pull/22455). The magnitude for the graphics-queue variant on an RX 9070 XT was +1.0% and +4.8% tg at 20 and 99 layers, with one prompt-processing case at -2.7% (https://github.com/ggml-org/llama.cpp/pull/20551). And on this rig the dominant term is bandwidth, not queue occupancy: 385 MB in 68 ms is about 5.7 GB/s, well under what a 2080 SUPER can move, so a second queue has little idle time to fill.

FOR: where independent work exists, overlap is measurable. The Vulkan-Samples async compute case study reports 21.8 ms against 22.9 ms, about 5%, once the fragment queue stops starving (https://gpuopen-librariesandsdks.github.io/Vulkan-Samples/samples/performance/async_compute/), and AMD's DOOM write-up reports a common 7% whole-frame gain from async compute over about 50% of the frame (https://gpuopen.com/learn/vulkan-and-doom/). The semaphore chain is what makes double-buffered staging safe without a host wait, which is the actual prerequisite for overlapping block N+1's upload with block N's compute.

DECIDE: IN-FLIGHT (owner WuBuMM, gate: a timed 385 MB host-to-device copy on the transfer-only family versus the compute family on this exact card; if the delta is under 5%, delete the transfer-queue path). Local `vulkaninfo` on the RTX 2080 SUPER, driver 617.42, shows the hardware can do it: family 0 has 16 graphics/compute/transfer queues, family 1 has 2 transfer-only queues, family 2 has 8 compute/transfer queues. Available is not the same as faster, and llama.cpp's own finding is that it is not faster on NVIDIA.

RULE: keep exactly two 385 MB staging slots and never host-wait between copy and compute — signal one timeline value at the end of the copy batch and wait on that value at the head of the compute submit. Weights stay quantised in VRAM and are dequantised in the matmul shader, as `mul_mmq.comp` does with `dequant_funcs.glsl` (https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq.comp), so the 19 ms f32 expansion disappears rather than being overlapped.

## Hop 4: timeline semaphores or binary fences for a weight-staging ring, and which one removes the per-submit stall?

LOCATE: llama.cpp creates timeline semaphores with `VkSemaphoreTypeCreateInfo` (`ggml_vk_create_timeline_semaphore`, L1161-L1172), increments a host-side value per transfer batch, signals it in `VkTimelineSemaphoreSubmitInfo` chained onto `VkSubmitInfo` (L1016-L1033), and waits by value on the device side. The final wait is still a binary fence: `waitForFences` plus `resetFences` when submissions are serialised (L15358-L15361), otherwise an "almost_ready" fence at about 80% of the graph followed by a `getFenceStatus` spin loop (L350-L375).

AGAINST: the semaphore type is not where the speed came from. PR #12630 attributes the gain to the spin: waking from `waitForFences` leaves a bubble that "costs a few percent", and the hybrid wait gave up to 5% on NVIDIA/Windows, while another tester in the same PR measured under 1% (https://github.com/ggml-org/llama.cpp/pull/12630). PR #20518 swapped a fence for a timeline semaphore to fix a reset race, not to go faster, and the author explicitly judged a timeline semaphore heavier than an event for in-queue ordering (https://github.com/ggml-org/llama.cpp/pull/20518). The spec also constrains the win: a signal value must be greater than the semaphore's current value (VUID-VkSubmitInfo2-semaphore-03882) and greater than a wait on the same semaphore inside the same submit (VUID-VkSubmitInfo2-semaphore-03881), so the counter needs a single owner.

FOR: a timeline removes two failure modes that a per-submit fence pair creates. There is no `resetFences`, so no window where a fence is reset while still pending, and the host can wait on a value with `vkWaitSemaphores` regardless of which submission will satisfy it (https://docs.vulkan.org/refpages/latest/refpages/source/vkWaitSemaphores.html). Binary semaphores carry the stricter rule that the signal must already be submitted before any command that may wait on it can be recorded (https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_timeline_semaphore.html), which is exactly the ordering a multi-queue staging ring is easy to get wrong.

DECIDE: CLOSED, split by role. One timeline semaphore per direction (copy-done, compute-done) with a monotonically increasing value for every ring edge and for any ring deeper than two frames; one binary fence for the single end-of-block host wait, wrapped in the hybrid wait-then-spin pattern. The measured ceiling for the fence half is 5% on NVIDIA/Windows and under 1% for at least one other tester, so it is a correctness and variance fix more than a throughput fix.

RULE: delete the 31 fence waits per block and keep one. Never call `resetFences` on a fence that a pending submission may still signal; if a ring slot needs its own completion tracking, give it a timeline value instead of a fence.

## Hop 5: what removes GPU idle between dependent ops when the graph is fixed — CUDA graphs, and which Vulkan equivalents are real here?

LOCATE: NVIDIA's CUDA Graphs post measures a 2.9 microsecond kernel costing 9.6 microseconds per launch with per-kernel synchronisation, 3.8 microseconds with overlapped launches, and 3.4 microseconds once the work is captured into a graph and launched with `cudaGraphLaunch` (https://developer.nvidia.com/blog/cuda-graphs/). The follow-up measures repeat-launch CPU overhead on Ampere dropping from 2 microseconds plus 200 ns per node to a nearly constant 2.5 microseconds plus about 1 ns per node for graphs of 10 or more nodes, with the O(n) behaviour returning on pre-Ampere hardware (https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements). The Vulkan side of the same idea in llama.cpp is a ring of primary command buffers that are recorded once and replayed, with `resetCommandPool` called only every 10 buffers (L1195-L1205).

AGAINST: three of the named Vulkan "equivalents" do not do this job. Secondary command buffers must not be submitted to a queue at all; `vkCmdExecuteCommands` embeds them in a primary, so the submit count is unchanged and only recording cost moves (https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdExecuteCommands.html). `VK_KHR_device_group` is a multi-device facility for a logical device spanning several physical devices (https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_device_group.html), which on a single 2080 SUPER is a no-op. Device-generated commands do exist here — `vulkaninfo` lists `VK_EXT_device_generated_commands` revision 1 on driver 617.42 — but nothing in ggml uses them, and they add a preprocessing and shader-object path with no published inference numbers. Indirect dispatch is likewise absent: the backend C++ sources contain no `vkCmdDispatchIndirect` call and every dispatch is direct with host-computed group counts in push constants (`ggml-vulkan-common.h` L290-L346).

FOR: pre-recorded replay is the transferable mechanism, and it is free at replay time. CUDA's numbers bound what removing per-op launch cost can buy — overhead falls from 6.7 to 0.5 microseconds per 2.9 microsecond kernel, roughly 3x on that microbenchmark — and llama.cpp's residual 0.21 ms of idle per 10 ms of GPU time after all of its batching shows the scale of the bubble that remains once replay is in place (PR #10499).

DECIDE: CLOSED. Replay a cached primary command buffer per block and re-record only when shape or buffer handles change; do not build a device-generated-commands path for this engine, do not reach for `VK_KHR_device_group`, and do not add indirect dispatch while every grid is static. Secondary command buffers are worth it only if re-recording a block ever becomes measurably expensive, which 31 dispatches are not.

RULE: key the cached command buffer on block index, tensor shapes and buffer handles; re-record on any mismatch and assert the hit rate. The remaining idle after that is fence wake-up latency, which is Hop 4's problem, not a command-buffer problem.

## Composite rule set for WuBuMM

1. One command buffer, one `vkQueueSubmit`, one fence wait per block replaces 31 submit/wait pairs; the 8.1 ms average per pair cannot be submission cost, so most of the 250 ms should disappear on the first correct implementation — predicted from the mechanism, not yet measured.
2. Descriptor sets are allocated at init and recycled by a counter; `vkAllocateDescriptorSets` and `vkUpdateDescriptorSets` never run per dispatch unless the bindings actually changed.
3. Weights stay resident and quantised. A 385 MB per-block upload is the anomaly, not the baseline: llama.cpp loads weights once into device-local buffers and only streams when the model does not fit (`ggml_backend_vk_buffer_set_tensor`, L14878, and the partial-offload path fixed in PR #19976).
4. If streaming is unavoidable, two staging slots plus one timeline semaphore per direction, with the wait on the device side, never on the host.
5. No indirect dispatch, no device-generated commands, no descriptor indexing, no `VK_KHR_device_group` until a measurement asks for one of them.
6. Every one of these is a candidate for an A/B with a disable flag, because the published magnitudes come from other GPUs, other drivers and in one case a translation layer.

## Open measurements (UNVERIFIED)

- The 68 ms upload, 19 ms dequantise and 250 ms dispatch figures are the briefing's, not re-measured here; the 5.7 GB/s and 8.1 ms per pair figures are arithmetic on them.
- Whether a transfer-only queue beats the compute queue for a 385 MB copy on this 2080 SUPER is unmeasured; llama.cpp reports no NVIDIA gain, and this card does expose 2 transfer-only queues.
- Whether descriptor-set reuse is worth anything on native NVIDIA Windows is unmeasured and disputed upstream; the translation-layer figures do not transfer.
- The expected end state (one submit and one wait per block, weights resident, dequant in-shader) is a prediction from the mechanism, not a benchmark result.

## Sources

- https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/ggml-vulkan.cpp
- https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/ggml-vulkan-common.h
- https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp
- https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq.comp
- https://github.com/ggml-org/llama.cpp/pull/10499
- https://github.com/ggml-org/llama.cpp/pull/12630
- https://github.com/ggml-org/llama.cpp/pull/19976
- https://github.com/ggml-org/llama.cpp/pull/20518
- https://github.com/ggml-org/llama.cpp/pull/22455
- https://github.com/ggml-org/llama.cpp/pull/20551
- https://github.com/ggml-org/llama.cpp/pull/29280
- https://github.com/ggml-org/llama.cpp/issues/21724
- https://github.com/ggml-org/llama.cpp/discussions/33057
- https://github.com/benjigill/llama.cpp/pull/29
- https://traversannan.com/posts/inkling-2-mini-7900xt-vulkan-hill-climb/
- https://developer.nvidia.com/blog/cuda-graphs/
- https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements
- https://gpuopen-librariesandsdks.github.io/Vulkan-Samples/samples/performance/async_compute/
- https://gpuopen.com/learn/vulkan-and-doom/
- https://docs.vulkan.org/refpages/latest/refpages/source/VkSubmitInfo2.html
- https://docs.vulkan.org/refpages/latest/refpages/source/vkWaitSemaphores.html
- https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_timeline_semaphore.html
- https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdExecuteCommands.html
- https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_device_group.html
- https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_device_generated_commands.html
