# RESEARCH LOOP 1 — Vulkan GPU timestamp profiling for WuBuMM (C11, Vulkan 1.3, Win11, RTX 2080 SUPER)

Scope: device-side timestamps only. No printf timing, no stderr deltas, no vendor counters.
Premises taken as given (project measurements, not re-derived here): ~31 dispatches per transformer block,
~250 ms/block unaccounted wall time, 68 ms/block for a 385 MB upload, 19 ms/block dequant, single Vulkan 1.3
device, dispatches submitted one at a time with a fence wait each, `src/wubumm_vk2.c` as the submit path.

The document answers five questions in order. The last one is the question that matters: is the GPU idle
waiting for the CPU submit loop, or is it busy.

---

## Hop 1: What is the minimal spec-legal sequence to obtain a GPU-side duration, and what do `timestampValidBits` and `timestampPeriod` actually promise?

LOCATE: A timestamp is written by recording `vkCmdWriteTimestamp2` into a command buffer against a query pool
created with `VK_QUERY_TYPE_TIMESTAMP`, then read back with `vkGetQueryPoolResults`; the number of meaningful
bits comes from `VkQueueFamilyProperties::timestampValidBits` and the nanosecond scale comes from
`VkPhysicalDeviceLimits::timestampPeriod`. Sources:
https://docs.vulkan.org/spec/latest/chapters/queries.html#queries-timestamps and
https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdWriteTimestamp2.html and
https://docs.vulkan.org/refpages/latest/refpages/source/vkGetQueryPoolResults.html

AGAINST: Two timestamps do not measure "the cost of the commands between them". The write "defines an
execution dependency on commands that were submitted before it" limited to the named stage, and
"Implementations may write the timestamp at any stage that is logically later than `stage`" — so a delta is
the distance between two driver-chosen latch events, not an isolated command duration. On a queue where
adjacent dispatches overlap, the interval between two writes includes work that the second command had
already started. A pair also cannot distinguish "GPU busy" from "GPU stalled on a barrier": both look like
elapsed time. Two further concrete failure modes: a 32-bit read truncates or saturates the value
(`VK_QUERY_RESULT_64_BIT` exists because of this — the Khronos sample computes that at a 1 ns period a
32-bit result overflows "after only about 0.43 seconds"), and `VK_QUERY_RESULT_WAIT_BIT` blocks the host
until the query becomes available, which converts a profiler into a serialization device.

FOR: The spec text is explicit on all four points. On the write: "When `vkCmdWriteTimestamp2` is submitted to
a queue, it defines an execution dependency on commands that were submitted before it, and writes a timestamp
to a query pool." On latching: "Implementations may write the timestamp at any stage that is logically later
than `stage`." On the bits: "`timestampValidBits` is the unsigned integer count of meaningful bits in the
timestamps ... The valid range for the count is 36 to 64 bits, or a value of 0, indicating no support for
timestamps" (https://docs.vulkan.org/refpages/latest/refpages/source/VkQueueFamilyProperties.html), and
"Bits outside the valid range are guaranteed to be zeros" — so no masking is required on read. On the scale:
"`timestampPeriod` is the number of nanoseconds required for a timestamp query to be incremented by 1"
(https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceLimits.html) — a float, not
necessarily integral, and not guaranteed to be 1.0 on any particular GPU. Result layout: "Timestamp queries
write one unsigned integer value", so with `VK_QUERY_RESULT_64_BIT` the stride is 8 bytes and a contiguous
array read needs `stride = 8` and `dataSize` of at least 8 per query.

The complete sequence, checked line by line against the Vulkan SDK 1.4.357.0 headers on this machine
(`VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT = 0x00000001ULL`, `VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT =
0x00010000ULL`, exact prototypes from `vulkan_core.h`):

```c
#include "vulkan/vulkan.h"
#include "windows.h"
#include "stdlib.h"

/* Pool layout per block: q[0] = block start, then a start/end pair per dispatch,
   then q[2D+1] = block end.  D = 31 gives exactly 64 queries. */
typedef struct {
    VkQueryPool pool;
    uint32_t    queries;    /* 2 + 2*D */
    float       period_ns;  /* limits.timestampPeriod, ns per tick */
    int         enabled;
} wubu_ts_t;

static int wubu_ts_init(VkDevice dev, VkPhysicalDevice phys, uint32_t family,
                        uint32_t dispatches, wubu_ts_t *ts)
{
    VkPhysicalDeviceProperties props;
    VkQueueFamilyProperties *qf;
    uint32_t n = 0;

    ts->enabled = 0;
    ts->pool = VK_NULL_HANDLE;
    vkGetPhysicalDeviceProperties(phys, &props);
    ts->period_ns = props.limits.timestampPeriod;

    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, NULL);
    qf = (VkQueueFamilyProperties *)calloc(n, sizeof(*qf));
    if (qf == NULL) return 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, qf);
    /* Gate on the family that owns the command pool, not on a device-wide limit. */
    if (family != n && qf[family].timestampValidBits != 0 && ts->period_ns != 0.0f) ts->enabled = 1;
    free(qf);
    if (ts->enabled == 0) return 0;   /* caller falls back to host QPC timing */

    VkQueryPoolCreateInfo ci;
    ci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    ci.pNext = NULL;
    ci.flags = 0;
    ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    ci.queryCount = 2u + 2u * dispatches;
    ci.pipelineStatistics = 0;
    if (vkCreateQueryPool(dev, &ci, NULL, &ts->pool) != VK_SUCCESS) {
        ts->enabled = 0;
        return 0;
    }
    ts->queries = ci.queryCount;
    return 1;
}

static void wubu_ts_block_begin(VkCommandBuffer cb, wubu_ts_t *ts)
{
    if (ts->enabled == 0) return;
    /* Reset executes before the writes that follow in submission order. */
    vkCmdResetQueryPool(cb, ts->pool, 0, ts->queries);
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, ts->pool, 0);
}

static void wubu_ts_dispatch_begin(VkCommandBuffer cb, wubu_ts_t *ts, uint32_t d)
{
    if (ts->enabled == 0) return;
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, ts->pool, 1u + 2u * d);
}

static void wubu_ts_dispatch_end(VkCommandBuffer cb, wubu_ts_t *ts, uint32_t d)
{
    if (ts->enabled == 0) return;
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, ts->pool, 2u + 2u * d);
}

/* Call once per block, after the block's fence has signaled. */
static int wubu_ts_read(VkDevice dev, wubu_ts_t *ts, uint64_t *out)
{
    if (ts->enabled == 0) return 0;
    return vkGetQueryPoolResults(dev, ts->pool, 0, ts->queries,
                                 (size_t)ts->queries * sizeof(uint64_t), out,
                                 sizeof(uint64_t),
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS;
}

/* ticks to nanoseconds; unsigned subtraction is correct because later writes never go backwards
   unless the value overflowed its 64-bit width, which at any plausible tick rate takes decades. */
static double wubu_ts_ns(const wubu_ts_t *ts, uint64_t later, uint64_t earlier)
{
    return (double)(later - earlier) * (double)ts->period_ns;
}
```

What these numbers CAN give: per-dispatch elapsed time on the device clock; block-level GPU busy time; the
ratio of GPU busy time to wall clock; and, once timestamps from consecutive submissions are kept (Hop 5), the
idle interval between them. What they CANNOT give: any split of a dispatch into memory stalls versus
execution stalls (that needs performance counters, a different mechanism), any view of queues you did not
instrument, any host-side cost, any interval finer than one tick or finer than the driver's latch granularity,
and any attribution of why the GPU is idle.

DECIDE: Use `vkCmdWriteTimestamp2` with a 64-bit result read, a per-block pool of `2 + 2*D` queries (64 at D=31), one reset and one readback per block, never per dispatch.

RULE: Record timestamps around every dispatch but read them exactly once per block with `VK_QUERY_RESULT_64_BIT` and no stride tricks, and treat every delta as "an interval between two latch events", never as "the cost of that dispatch" when writing conclusions into the perf log.

---

## Hop 2: Do calibrated timestamps fix anything real here, and should the engine enable KHR or EXT?

LOCATE: `VK_KHR_calibrated_timestamps` returns "calibrated timestamps obtained quasi simultaneously from two
time domains" plus a maximum deviation, which is what lets a device tick number and a host
`QueryPerformanceCounter` reading be placed on one axis. Sources:
https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_calibrated_timestamps.html and
https://docs.vulkan.org/refpages/latest/refpages/source/vkGetCalibratedTimestampsKHR.html and
https://docs.vulkan.org/refpages/latest/refpages/source/VkTimeDomainKHR.html

AGAINST: Calibration does not make the GPU clock more accurate and does not remove submission latency; it only
supplies an offset and an error bound at one instant. The spec warns the bound moves: "The maximum deviation
may vary between calls ... even for the same set of time domains" and "applications are expected to re-calibrate
the timestamps on a regular basis" because extrapolation drifts. It also costs a driver call that may itself
take microseconds, so it cannot be called per dispatch. And the extension does not tell you which of the two
clocks is "right" — if the offset is stale by 2 ms, every gap you compute is wrong by 2 ms in the same
direction, which is indistinguishable from a real 2 ms bubble unless you print the deviation next to it.
Finally the platform naming is a trap: `VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR` is the Windows domain, and
the Vulkan Validation Layers profiling document states the reverse mapping ("... QUERY_PERFORMANCE_COUNTER on
Unix"), which is wrong on its face and shows that this detail must be enumerated at runtime, not assumed.

FOR: The mechanism is exactly what the WuBuMM question needs. `vkGetCalibratedTimestampsKHR` takes an array of
`VkCalibratedTimestampInfoKHR` (each with a `sType`, `pNext`, `timeDomain`) and returns one timestamp per domain
plus "the strictly positive maximum deviation, in nanoseconds, of the calibrated timestamp values". The device
domain is defined as the one whose values "use the same units and are comparable with device timestamp values
captured using `vkCmdWriteTimestamp` or `vkCmdWriteTimestamp2` and are defined to be incrementing according to
the `timestampPeriod` of the device", and the Windows domain is "the performance counter (QPC) time domain
available on Windows ... comparable with platform timestamp values captured using that API". Crucially for a
multi-queue engine, the spec states: "An implementation supporting `VK_KHR_calibrated_timestamps` or
`VK_EXT_calibrated_timestamps` will use the same time domain for all its `VkQueue` so that timestamp values
reported for `VK_TIME_DOMAIN_DEVICE_KHR` can be matched to any timestamp captured through
`vkCmdWriteTimestamp` or `vkCmdWriteTimestamp2`." That sentence is the licence to compare the compute queue's
timestamps with the upload queue's, which matters because `wubumm_vk2.c` submits copies on separate
`copy_queue` / `upload_queue` / `batch_queue` handles. On versions: EXT is "Not ratified", last modified
2018-10-04, and is "Promoted to `VK_KHR_calibrated_timestamps` ... All functionality in this extension is
included in `VK_KHR_calibrated_timestamps`, with the suffix changed to KHR"
(https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_calibrated_timestamps.html), so KHR is the name to prefer with
EXT as the fallback path. Independent confirmation that this pairing is the practical one: the Khronos
Validation Layers' own Tracy GPU backend "implicitly relies on the following Vulkan features:
VK_EXT_calibrated_timestamps VK_EXT_host_query_reset"
(https://chromium.googlesource.com/external/github.com/KhronosGroup/Vulkan-ValidationLayers/+/00fe30a88738f74e67a730e381f6f18d942807b3/layers/profiling/profiling.md).

Minimal calibration call, matching the prototype
`VkResult vkGetCalibratedTimestampsKHR(VkDevice, uint32_t, const VkCalibratedTimestampInfoKHR*, uint64_t*, uint64_t*)`:

```c
typedef struct { double dev_ns_at_cal, host_ns_at_cal, max_dev_ns; } wubu_clock_t;

static wubu_clock_t wubu_clock_calibrate(VkDevice dev, float period_ns)
{
    VkCalibratedTimestampInfoKHR info[2];
    uint64_t ts[2] = {0, 0}, maxdev = 0;
    LARGE_INTEGER f, q;
    wubu_clock_t c = {0.0, 0.0, 0.0};

    info[0].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR;
    info[0].pNext = NULL;
    info[0].timeDomain = VK_TIME_DOMAIN_DEVICE_KHR;
    info[1] = info[0];
    info[1].timeDomain = VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR;

    if (vkGetCalibratedTimestampsKHR(dev, 2, info, ts, &maxdev) != VK_SUCCESS) return c;
    QueryPerformanceFrequency(&f);
    c.dev_ns_at_cal  = (double)ts[0] * (double)period_ns;
    c.host_ns_at_cal = (double)ts[1] * 1e9 / (double)f.QuadPart;
    c.max_dev_ns     = (double)maxdev;
    QueryPerformanceCounter(&q);   /* sanity: host_qpc_ns - c.host_ns_at_cal is the call cost */
    return c;
}
/* Map any device timestamp onto the host axis: host_ns ~= dev_ts*period_ns + (host_ns_at_cal - dev_ns_at_cal). */
```

DECIDE: Enable `VK_KHR_calibrated_timestamps` with `VK_EXT_calibrated_timestamps` as fallback, pair the device domain with `VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR` on Windows, and recalibrate at least once per block while printing the returned maximum deviation beside every gap number.

RULE: Stamp every report line with the calibration deviation in nanoseconds, and refuse to call a gap "real" unless it exceeds that deviation by at least one order of magnitude.

---

## Hop 3: Is `timestampComputeAndGraphics` sufficient gating, and what is the correct fallback when a queue family reports `timestampValidBits == 0`?

LOCATE: The authoritative gate is the queue family that owns the command pool; `timestampComputeAndGraphics`
only guarantees that families advertising graphics or compute support timestamps, so it says nothing about a
dedicated transfer family. Sources:
https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceLimits.html and
https://docs.vulkan.org/refpages/latest/refpages/source/VkQueueFamilyProperties.html and
https://docs.vulkan.org/samples/latest/samples/api/timestamp_queries/README.html

AGAINST: `timestampComputeAndGraphics` is a device-wide convenience flag and using it as the only gate is a
portability bug with a validation error attached. A family with zero valid bits makes the record call illegal:
VUID-vkCmdWriteTimestamp2-timestampValidBits-03863 requires "The command pool's queue family must support a
non-zero `timestampValidBits`" (and the legacy call has the same rule as
VUID-vkCmdWriteTimestamp-timestampValidBits-00829). There is no device-side fallback for such a family — the
only honest fallback is host timing, which measures something different (submit-to-fence wall time, including
driver and OS latency), and conflating the two silently corrupts any comparison across blocks.

FOR: The limits page says precisely what the flag covers and nothing more: "`timestampComputeAndGraphics`
specifies support for timestamps on all graphics and compute queues. If this limit is VK_TRUE, all queues that
advertise the `VK_QUEUE_GRAPHICS_BIT` or `VK_QUEUE_COMPUTE_BIT` in the `VkQueueFamilyProperties`::`queueFlags`
support `VkQueueFamilyProperties`::`timestampValidBits` of at least 36."
(https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceLimits.html). The queue family page gives the range
and the zero case, and the Khronos sample spells out the two-step check that this project should copy: first
`timestampPeriod == 0` means no support at all, then "If not, we need to check if the queue we want to use
supports timestamps ... if `timestampValidBits == 0` ... throw". This is not hypothetical in this codebase:
`src/wubumm_vk2.c` currently creates the timestamp pool and then tests the device-wide flag
(`if (props.limits.timestampComputeAndGraphics != VK_TRUE) ... "VK_TIME: queue does not support timestamps"`),
while the same file submits work on `ctx->queue`, `ctx->copy_queue`, `upload_queue`, `batch_queue`, `stg_dev`
and `up_fence` slots that are created from queue families chosen elsewhere. A pool created for one family and
written from a command buffer allocated in another is exactly the case the flag does not cover, and the
enumerated family properties are already fetched in that file (`vkGetPhysicalDeviceQueueFamilyProperties` at
two call sites) but never consulted for `timestampValidBits`.

DECIDE: Replace the device-wide check with a per-family capability table built once at init (`family`, `timestampValidBits`, `timestampPeriod != 0`), gate pool creation and every write on the family that owns the command pool, and on a zero-bit family report host QPC numbers explicitly labelled as host numbers.

RULE: Never record a timestamp into a command buffer whose command pool family has `timestampValidBits == 0`; store the family's valid-bit count in the context beside the queue handle and assert it before the first write, so the profiler degrades to host timing instead of failing validation.

---

## Hop 4: What does one timestamp write cost, and how many timestamps per command buffer are actually practical?

LOCATE: Each write is one command carrying an execution dependency, each result is one 64-bit value, and
per-draw/per-dispatch instrumentation is a supported, shipping scale — the Khronos Validation Layers' Tracy GPU
backend writes timestamps for "draw, dispatch and trace rays commands" and at submit level inserts a timestamp
"before and after" every `vkQueueSubmit`. Sources: the spec dependency sentence at
https://docs.vulkan.org/spec/latest/chapters/queries.html#queries-timestamps and the VVL profiling notes at
https://chromium.googlesource.com/external/github.com/KhronosGroup/Vulkan-ValidationLayers/+/00fe30a88738f74e67a730e381f6f18d942807b3/layers/profiling/profiling.md and the 64-bit/overflow guidance at
https://docs.vulkan.org/samples/latest/samples/api/timestamp_queries/README.html

AGAINST: The cost is not the write, it is what the surrounding structure does with it, and the strongest
negative case is that instrumenting this engine as it is currently structured will produce numbers that do not
change any decision. With a fence wait after every dispatch, the GPU is guaranteed to drain to empty between
dispatches, so the sum of all per-dispatch intervals will be close to the sum of wall-clock times and the
profile will simply confirm the serialization that is already known. Second: the per-write cost on Turing is
not published by anyone I could find — no NVIDIA or Khronos document states nanoseconds per timestamp write, so
any claim that 62 writes add a specific overhead is UNVERIFIED and must be measured by A/B, not assumed. Third:
there is a real hang mode. VVL's document records it: the Tracy implementation "expects every profiled commands
to actually be submitted, otherwise due to the current query collecting algorithm queries made after
un-submitted commands will never be seen." A recorded-but-never-submitted command buffer leaves its queries
permanently unavailable, and `vkGetQueryPoolResults` with `VK_QUERY_RESULT_WAIT_BIT` then blocks forever. This
project has exactly that pattern in `wubumm_vk_record_begin` (`g_rec` records dispatches that may never be
submitted, and `H3_NO_RECORD` exists precisely because of it).

FOR: Pool arithmetic is not a constraint at this scale. At D=31 dispatches per block, the Hop 1 layout needs
`2 + 2*31 = 64` queries per block; at 8 bytes each that is 512 bytes per block, and 49 blocks is 3,136 queries,
about 25 KB. The spec constrains `queryCount` only to be greater than zero
(VUID-VkQueryPoolCreateInfo-queryCount-02763); there is no documented device limit that 3,136 queries
approaches. What the spec does constrain is the shape of each command: the write has a single-bit stage
(VUID-vkCmdWriteTimestamp2-stage-03859, "`stage` must only include a single pipeline stage"), a stage valid for
the queue family (VUID-vkCmdWriteTimestamp2-stage-03860), a pool of the timestamp type
(VUID-vkCmdWriteTimestamp2-queryPool-03861), an index below `queryCount`
(VUID-vkCmdWriteTimestamp2-query-04903), and — the one that bites on the second block — all queries used "must
be unavailable" (VUID-vkCmdWriteTimestamp2-None-03864), which is why the pool is reset at the top of every
block. `vkCmdWriteTimestamp2` also requires the `synchronization2` feature to be enabled
(VUID-vkCmdWriteTimestamp2-synchronization2-03858), so `VkPhysicalDeviceSynchronization2Features` with
`synchronization2 = VK_TRUE` must be in the device `pNext` chain or every write here is invalid. On the read
side, the constraints are `firstQuery + queryCount` at or below the pool size
(VUID-vkGetQueryPoolResults-firstQuery-09437), non-zero `stride` when `queryCount` is greater than one
(VUID-vkGetQueryPoolResults-queryCount-09438), and `dataSize` large enough for every result
(VUID-vkGetQueryPoolResults-dataSize-00817) — all satisfied by the single call in the Hop 1 sketch. Evidence
that 62 writes per block is unremarkable: a validation layer instruments every dispatch of every application and
still ships, and the Tracy GPU profiling documentation describes the Vulkan backend as managing a `VkQueryPool`
plus a circular ring of results because the write volume is high
(https://deepwiki.com/wolfpld/tracy/2.3-gpu-profiling — secondary, generated from the Tracy sources).

DECIDE: Budget 2 timestamps per dispatch (64 queries per block at D=31) and 1 readback per block, and bound the instrumentation's own cost with an A/B run (timestamps enabled versus disabled, same fence structure, same workload) before trusting any delta smaller than that measured cost.

RULE: Never call `vkGetQueryPoolResults` inside the dispatch loop and never leave a timestamped command buffer unsubmitted — reset the pool at the top of the block and read it once after the block fence, so an unsubmitted buffer cannot strand queries and wedge the next `WAIT_BIT` call.

---

## Hop 5: Is the GPU waiting on the CPU submit loop, or is it busy?

LOCATE: The device-side test is gap accounting on the GPU clock: bracket each submission with a start and an end
timestamp, then compute the idle interval `start(k+1) - end(k)`; if the sum of those gaps dominates wall time,
the GPU is starved, and calibration against QPC attributes each gap to host-side phases. A "bubble" is defined
as "a period where the GPU is idle because it is waiting for a synchronization dependency that hasn't been met
yet", with "CPU-GPU Synchronization: The CPU isn't submitting work fast enough, or it's waiting for a fence from
a previous frame too early" named as a root cause. Source:
https://docs.vulkan.org/guide/latest/profiling.html

AGAINST: Three things blunt the test, and they must be stated before any number is quoted. First, with one
submission in flight and a fence wait after each, gaps are structurally guaranteed — the measurement sizes the
problem but cannot, by itself, say whether the CPU was still recording, still inside `vkQueueSubmit`, or whether
the fence signal itself was late. Only host-side stamps around those three calls separate them. Second, the
measurement sees only the queue you instrumented: if the upload queue is busy during a "gap" on the compute
queue, the gap is not idle GPU, it is idle compute queue, and calling it a bubble is wrong. Third, NVIDIA's own
guidance for this exact question points outside the API — "Check for gaps in execution on GPU using Nsight
Systems, GPUView, or `NvAPI_GPU_ClientRegisterForUtilizationSampleUpdates`"
(https://developer.nvidia.com/blog/vulkan-dos-donts/) — and there is a documented conflict about cross-queue
comparability: the Khronos sample asserts "you can't compare timestamps taken on different queues"
(https://docs.vulkan.org/samples/latest/samples/api/timestamp_queries/README.html), while the spec's time-domain
text says an implementation supporting calibrated timestamps "will use the same time domain for all its
`VkQueue`". That conflict is UNVERIFIED for this specific driver until measured on the 2080 SUPER; until then,
compare across queues only within one calibrated session and flag the numbers if the two disagree.

FOR: The deciding arithmetic is three sums over one run, all on the device clock: total GPU busy time
(sum of `end - start` per submission), total gap time (sum of `start(k+1) - end(k)`), and wall clock. If busy
plus gap equals wall clock and gap is the larger term, the GPU is starved and the fix is on the CPU side or in
the submission structure. NVIDIA states the mechanism plainly: "If a queue submission is processed on the GPU
faster than new ones can be submitted on the CPU, it will result in wasted / idle GPU cycles", and, decisively
for the fix, "compute work from one command buffer can't overlap with compute work in subsequent command
buffers, even if there are no barriers". That is the structural reason 31 dispatches each in their own
submission plus a fence wait cannot overlap: the batching window, not the timestamp, is the lever. A published
measurement of the same shape (a draw at "525.4 us GPU" against "802.9 us submit->done incl. CPU overhead" on a
driver reporting `timestampPeriod: 10.0 ns`) shows what the split looks like when the pipeline is starved
(https://techoverflow.net/2026/09/27/how-to-profile-vulkan-gpu-time-with-timestamp-queries/). Tracy and the VVL
backend take the coarse route for the same reason: "for every `vkQueueSubmit`, a timestamp is inserted before
and after its submissions. This way only actually executed GPU workloads will be profiled."
(https://chromium.googlesource.com/external/github.com/KhronosGroup/Vulkan-ValidationLayers/+/00fe30a88738f74e67a730e381f6f18d942807b3/layers/profiling/profiling.md).

Run-long gap ledger (no reset inside the run; one pair per submission, pool sized 2 × submissions):

```c
/* Recorded on every submission k, in the same command buffer as the work. */
static void wubu_ts_submit_range(VkCommandBuffer cb, VkQueryPool run_pool, uint32_t k)
{
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, run_pool, 2u * k);
    /* ... dispatches for this submission, no per-dispatch readback ... */
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, run_pool, 2u * k + 1u);
}

/* Host side, after the last fence: one read of 2*subs queries for the whole run. */
static void wubu_ts_run_account(const wubu_ts_t *ts, const uint64_t *q, uint32_t subs,
                                double *busy_out, double *gap_out)
{
    double busy = 0.0, gap = 0.0;
    uint32_t k;
    if (subs == 0) { *busy_out = 0.0; *gap_out = 0.0; return; }
    for (k = 0; k + 1u != subs; ++k) {
        busy += wubu_ts_ns(ts, q[2u * k + 1u], q[2u * k]);
        gap  += wubu_ts_ns(ts, q[2u * k + 2u], q[2u * k + 1u]);  /* idle between submissions */
    }
    busy += wubu_ts_ns(ts, q[2u * subs - 1u], q[2u * subs - 2u]); /* last submission */
    *busy_out = busy;
    *gap_out  = gap;
}

/* Attribution per gap needs host stamps mapped onto the same axis (Hop 2 offset):
   t0 = QPC immediately before vkQueueSubmit(k+1)
   t1 = QPC immediately after  vkQueueSubmit(k+1)
   t2 = QPC when vkWaitForFences(k+1) returned
   gap ~= (t1 - t0) + (gpu_start(k+1) - t1) + (t0 - fence_signal(k)).
   Dominated by (t1 - t0): recording/submit cost. Dominated by (gpu_start - t1): driver or queue latency
   after the submission returned. Dominated by (t0 - fence_signal): the fence round trip itself. */
```

DECIDE: Run the three-sum experiment first — GPU busy, GPU gap, wall clock — and if the gap term dominates, stop profiling and restructure to one command buffer per block with two frames in flight, then re-measure; timestamps tell you the size of the bubble, host stamps tell you which of the three host phases owns it.

RULE: Report every profiling run as the triplet (GPU busy, GPU idle gap, wall clock) from a run-long, never-reset timestamp pool, because a per-dispatch duration list cannot distinguish a slow GPU from an idle one and will otherwise be read as proof of the wrong bottleneck.

---

## Summary of the loop

1. `vkCmdWriteTimestamp2` into a `VK_QUERY_TYPE_TIMESTAMP` pool, 64-bit read, `timestampPeriod` scales ticks to
   nanoseconds, `timestampValidBits` says whether that family can write at all.
2. Calibrated timestamps (KHR preferred, EXT fallback) put device ticks and QPC on one axis and guarantee one
   time domain across all queues; recalibrate often and keep the deviation.
3. Gate on the queue family's `timestampValidBits`, never on `timestampComputeAndGraphics` alone; with zero bits
   the only honest fallback is host timing, labelled as such.
4. 64 queries per block at 31 dispatches is trivial volume; the traps are the `synchronization2` feature, the
   "queries must be unavailable" rule, and reading with `WAIT_BIT` on buffers that were never submitted.
5. The actual answer to "is the GPU waiting on the CPU" is the gap sum from a run-long pool: gaps that dominate
   wall clock mean starvation, and NVIDIA's "compute work from one command buffer can't overlap with compute work
   in subsequent command buffers" says the fix is batching per block, not a faster submit loop.

Unverified items, stated as such: per-write timestamp cost on Turing (no vendor figure located); cross-queue
comparability on this specific driver (spec and sample disagree); `timestampPeriod` value on the 2080 SUPER
(query it, do not assume 1.0).
