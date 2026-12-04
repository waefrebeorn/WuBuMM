# H3 attention: what the ledger actually says

All numbers below are from one binary (`build/h3vk2_pi_tiled_vk.exe`, Vulkan-only, CUDA compiled
out), one model (`minimax_h3_pi2step_1_5_i8_v2.safetensors`), one shape (`LATENT_T=107 H=16 W=28`,
11984 tokens, 56 heads, hdim 128, 50 blocks), on the TU104 (RTX 2080 SUPER, 48 SM, 496 GB/s).
Device-side timings come from `H3_VK_TIME=1`, which stamps the same queue in submission order.

## The split (86.40 s wall, one run)

```
id   shader                       count   gpu_ms    avg_ms   %gpu
101  flash_attn_cm2_shader            50  32380.2    647.60   56.2
 78  gemm_coopmat_v13_shader        350   22404.6     64.01   38.9
 92  convrot_i8_f16_shader          350    1468.2      4.19    2.5
 62  f32_to_f16_shader              200     252.8      1.26    0.4
 94  elementwise_mul_rows_shader    200     230.2      1.15    0.4
 21  swiglu_shader                   50     224.6      4.49    0.4
100  qknorm_rope_v1_shader           50     182.6      3.65    0.3
  9  elementwise_add_shader         100     167.5      1.68    0.3
 55  rmsnorm_generic_shader_data    100     167.1      1.67    0.3
 95  elementwise_add_rows_shader    100     115.4      1.15    0.2
TOTAL gpu 57620.7 ms | device-idle gap 20633.8 ms (35.8% of gpu) | host span 57847.6 ms
```

Two thirds of the run is attention plus GEMM, and a further quarter is the GPU sitting idle while the
host submits. There is nothing else worth touching yet.

## Efficiency, which is the real finding

Attention moves `2 * 2 * 56 * 11984^2 * 128` = **4.12 TFLOP per call**, so 647.60 ms is
**6.4 TFLOP/s**. The GEMM kernel in the same run sustains about **28 TFLOP/s** against TU104's
~89 TFLOP/s fp16 tensor peak. Attention is therefore **4.4x less efficient than our own GEMM**, and
that gap, not the byte traffic, is the 32 s.

Measured variants, same harness, 50/50 blocks each:

| kernel | BR | BC | K/V width | ms/call |
|---|---|---|---|---|
| flash_attn_cm2 | 32 | 16 | f32 | 647.60 |
| flash_attn_cm3 | 64 | 16 | f32 | 629.32 |
| flash_attn_cm1 | 64 | 32 | f32 | 561 (recorded in cm2's header, re-bench pending) |

BR 32 -> 64 halves K/V re-reads and bought only 2.8%, which is the measurement that killed the
bandwidth hypothesis the cm2/cm3 headers were built on. Do not re-derive traffic arguments from
`attn_kv_decl.glsl` without checking this table first: the kernel is not bandwidth-bound at this
shape, so f16 K/V is a footprint feature (and an exactness-neutral one, f16->f32->f16 is exact),
not a speed feature.

## Next, in order of payoff

1. **Attention shape, not bytes.** The GEMM runs 256x256 tiles with 32 warps; attention runs 4 warps
   with a 32x16 score tile, so each `coopMatMulAdd` chain over K=128 is followed by a softmax
   round-trip. Wider BC lengthens the MMA chain per softmax pass. Constraint: TU104 gives 64 KB of
   shared per workgroup, and BR=64/BC=32 already needs 48.4 KB, so the shape cannot grow again
   without staging K/V from f16 or splitting the score tile. Measure each step with
   `bash tools/attn_bench.sh`; it refuses to count a config that does not finish 50/50 blocks.
2. **Batch the block's dispatches.** 31 dispatches per block, only 3 of them (`wubumm_vk_batch_*`,
   the QKV GEMMs) share a submit. Every other dispatch creates a descriptor set, records, submits and
   waits on its own fence, which is the documented queue-starvation pattern and is worth 20.6 s here
   (13 ms of idle per dispatch). Batching is the fix, and it does not change any maths.
3. Only after those: reconsider K/V width, then tile-level pipelining (double-buffered shared).

## Why the CUDA path is not coming back

CUDA-attention measured 4145.4 ms/step against 3865.5 ms for Vulkan, and its exported (host-visible)
Q/K/V buffers put 343 MB tensors in system RAM so attention read them over PCIe. The removal stands
on that, not on the old `0xC0000409` attribution, which was wrong: see `wubu_crt_guard.c`.

## 2026-12-04 — every number above was re-measured after a VRAM audit

A stale engine process (`C:\HOT\builds\WuBuMM\h3vk2_pi_tiled_vk.exe`, pid 82096) from an earlier
session was still resident and held **7.0 GiB**: `memory.used 7686 MiB / free 302 MiB`. Under that
pressure the engine's device-local allocations failed and silently fell back to host memory
(7x `VK-BUF: DEVICE_LOCAL alloc FAILED`), which produced three false conclusions in one session:
KV_HALF "crashed at block 5", the f32 control "died at block 14", and in-engine f16 attention
"1225.56 ms" against 531.43 ms in the isolated harness. After `Stop-Process -Id 82096`: 681 MiB used,
7307 MiB free. **Rule: check `nvidia-smi --query-compute-apps` before trusting any timing or any
allocation failure on this box.** Three 8 GB runs cannot share a card.

Clean-card A/B, same binary, same model, same shape, 50/50 blocks each:

| path | attn ms/call | pack ms/call | GPU total | idle | note |
|---|---|---|---|---|---|
| f32 `cm3` BR=64 | **630.80** | — | 55.77 s | 19.04 s (34.1%) | baseline |
| f16 `cm3h` BR=64 | 764.44 | 13.01 | 63.73 s | 20.90 s (32.8%) | net **-6.7 s** despite half the K/V bytes |

Two corrections to the earlier record:

- The **pack pass** was never a width problem: it ran at 332 MB/s because it read `x[p*2u]` at a
  32-byte stride across the warp. Rewritten as one contiguous `vec4` read + one `uvec2` write per
  thread it is **13.01 ms/call at 38.9 GB/s**, ~117x faster, and `rk=0 rv=0`. With the pack fixed the
  width question is finally clean, and the answer on TU104 is: f16 K/V is a **footprint** feature
  (saves 344 MB), not a speed one. The unpack in shared staging costs more than the traffic saves.
- In isolation (`tools/attn_replay.c`, BR=32) f16 still wins: `cm2` 604.55 ms vs `cm2h` 531.43 ms,
  every probed head at `gpu_vs_ref 1.000000`. So the loss is specific to the in-engine path at BR=64,
  not to the format. Recorded as an open question, not a conclusion.

Open integrity question, flagged rather than assumed: `C:/HOT/cache/ref_default.bin` (4,601,864 B,
2026-12-03 17:18) is the file the `cos 1.000000000` gate compares against, but nothing in the repo
writes it — no `.py`, no env flag in the engine. Until the producer is identified and re-run, that
gate proves *reproducibility against a prior artifact*, not agreement with a MiniMax/torch reference.
A reference the producer cannot reproduce is dead: identify it before quoting the gate again.

### The "20.6 s device-idle gap" was a ledger artifact, and batching does not fix it

Step 2 of the plan above ("batch the block's dispatches, recover 20.6 s") is **falsified by three
independent measurements**, all on the clean card:

1. **The ledger over-counts.** `TOTAL gpu 55768.7 ms` of kernels inside a run whose 50 blocks measure
   `925.29 ms` each = 46.3 s of block wall. Sum of per-shader device time (55.77 s) cannot exceed the
   wall that contains it, so `dev_ms` is inflated; the 19.04 s "gap" is the excess, manufactured.
2. **The host is waiting, not starving.** Per-block instrumentation reads
   `DP block 50 desc=0.5 rec=0.8 submit=1.1 wait=947.0 clean=0.7 ms` against a 980 ms block: the host
   spends 947 ms *blocked on the fence*. A starved queue is the opposite signature.
3. **Disabling the ledger changes nothing.** Same config, `H3_VK_TIME=0`: block 50 `compute=920.95 ms`
   vs `925.29 ms` with the ledger, and every block within 1 ms. The profiler is not the cost, and
   removing the gap does not speed the engine up.

And the actual batching test, `H3_BLOCK_BATCH=1` (one submit + one fence per whole block, the change
the plan called for) made it **worse**: `TOTAL gpu 67696.5 ms`, idle gap **44.9 s (66.3%)**, 400 extra
`vkCmdCopyBuffer` for hazard copies, GEMM calls 203 instead of 350, plus fresh
`DEVICE_LOCAL alloc FAILED` at 154 MB and 77 MB. Batching traded 400 cheap submits for 400 copies and
lost 12 s. It is not enabled by default for a reason, and that reason is now measured rather than
remembered.

Corrected target order, with the numbers that survive scrutiny:

- **Attention is the whole game**: 630.80 ms of a 920 ms block (68%). It is compute-bound at
  6.4 TFLOP/s against GEMM's ~28 on the same device, so the lever is tile geometry (`BC`, not `BR`:
  BR 32->64 bought 2.8%, and cm1's wider BC is the untested claim) and the f16 staging path.
- **Kernel-side only after that.** Everything else in the block sums to <3%.
- Only *relative* numbers from this ledger are admissible until the timestamp brackets are fixed: the
  brackets are correct around `vkCmdDispatch`, but a per-shader total that exceeds the run's own wall
  time is not a measurement, it is an accounting bug to fix (likely query-pool slot reuse across
  submits). Do not quote `%gpu` shares from it until then.

## 2026-12-04 — attention head-to-head, measured properly (n=50, same regime)

The harness now (a) kills leftover engines, (b) refuses to measure under ~7,000 MiB free unless
forced, (c) polls up to 30 s for the driver to return a killed process's VRAM (it does not return it
instantly, and one single reading falsely refused a whole sweep), and (d) wraps each config in a
timeout and kills the child on rc=124 — because two timed-out runs previously left engines resident
at ~7.9 GB each and every later number silently measured host fallback.

Metric: median of the **host-side** `attn call` times across all 50 blocks. Not the ledger's
`attn_ms` (see the accounting-bug section above), and not the last call alone.

| config | BR | median | min | vs best |
|---|---|---|---|---|
| cm2 (default) | 32 | **508.77 ms** | 505.9 | — |
| cm3 | 64 | 547.55 ms | 543.4 | +7.6% |
| cm1 | 64 | 565.36 ms | 557.9 | +11.1% |

All three runs hit the **same five allocation failures**, so the comparison is regime-for-regime fair
and all three numbers include the same host-fallback penalty.

- **cm3 did not win.** I wrote it to halve K/V traffic by serving 64 queries per staged tile; it is
  7.6% slower than the kernel it was meant to replace. The shipping default (`flash_attn_cm2_shader`,
  BR=32) is already the fastest attention measured on this card. Do not "upgrade" to cm3.
- **cm1's wider BC loses** the same way (+11.1%). Wider BC was the last untested tile claim; it is now
  tested and it is negative.
- **BR is not a dial you can sweep freely.** The grid is expressed in units of BR and the kernels
  store whole BR-row tiles, so cm2 under-covers at 16/48 and writes past O at 64; cm3 requires
  exactly 64. Only cm2@32 and cm3/cml@64 are valid points. Any table that compares a kernel across
  BR values is comparing invalid dispatches.

### The 5 allocation failures are the real ceiling, not the kernel

Decoded from the sizes (`H=5376, IH=7168, FD=14336, T=11984, pad=12032`):

| bytes | what | count |
|---|---|---|
| 308,281,344 | `H*FD*4` — f32 FFN weight tile | 2 failed |
| 154,140,672 | `H*FD*2` — f16 FFN weight tile | 1 failed |
| 115,605,504 | `H*H*4` | 1 failed |
| 77,070,336 | `IH*H*2` — f16 qkv weight tile | 1 failed |

≈1.02 GB of weight memory lives in **system RAM** on every run, at 591 MiB free before the engine
even starts. Device-local census is ≈6.4 GiB of live buffers: 5×329 MB padded-FFN f16 activations,
4×245 MB `total_tokens*H` f32 buffers, 4×147 MB, 2×658 MB (`pad_rows*FD*4` = the f32 padded gate and
up the f16 GEMM writes), 2×247 MB, 1×655 MB. Attention cannot be made faster by a kernel rewrite while
its operands are on the far side of PCIe.

**Do not trust a census you had to decode by eye.** `H3_ALLOC_SITE=1` now makes every allocation print
`ALLOC-SITE line=<n> size=<bytes> ok=<n> type=<n>`, so the call site is named by the binary itself. This
was added because a hand-rolled `sort` over size+count columns produced two wrong conclusions in one
sitting: first a "1.435 GiB buffer" I dismissed as a sorting artefact, then the dismissal itself, when the
labelled census showed the allocation is real — `h3vk2_safetensors_v2.c:2362`, the hive arena. The tag
removes that class of error permanently.

### The 8.70 GiB asked for, and the five that do not fit (labelled census)

The engine requests **8.70 GiB over 48 allocations** on an 8,192 MiB card, before the 591 MiB the desktop
already holds. Largest first:

| bytes | call site | what |
|---|---|---|
| 1,541,406,720 | `:2362` | **hive arena**, `wubu_hive_bytes(g_hive, WUBU_PACK_F16)` |
| 689,963,008 ×2 | `:2404`,`:2405` | `gpu_gate_p`, `gpu_up_p` — f32 padded FFN outputs of the f16 GEMM |
| 687,210,496 | `:2280` | f32 gate/up (unpadded path, gated off under f16) |
| 344,981,504 ×5 | `:2186`,`:2188`,`:2190`,`:2193`,`:2403` | padded-FFN f16 activations |
| 308,281,344 ×3 | `:2788`,`:2789`,`:2790` | `bfg`,`bf1`,`bf2` — f32 FFN weight widen targets |
| 258,736,128 / 257,703,936 | `:2216`,`:2406` / `:2172`,`:2174`,`:2175`,`:2269` | hidden-state buffers |

Exactly five allocations silently land in host RAM (`DEVICE_LOCAL alloc FAILED ... type=1`), and the label
names them: **two of the three `bfg`/`bf1`(294 MB each), `res_i8_qkv`(110 MB), `res_i8_fc1`(147 MB),
`res_i8_fc2`(73.5 MB)** — ≈1.02 GB of *weights*, re-read on every block. The allocate call still returns
non-NULL (`ok=1`) because the allocator falls back quietly; only the `VK-BUF ... FAILED` line reveals it.
A run can therefore look healthy, report 50/50 blocks, and be running its weight reads over PCIe.

### The hive is the single biggest line item, and it is hardcoded to f16

The engine prints its own budget table:

```
HIVE CENSUS slots=2 elems/slot=385351680 | f16 1470.0 MB (735.0 MB/slot)
                                        | i8   735.0 MB (367.5) | i4 367.5 MB (183.8)
```

1470 MB at f16 against 735 MB at i8 and 367.5 MB at i4. The arena is created at `WUBU_PACK_F16`
unconditionally (`h3vk2_safetensors_v2.c:2362`) while the API already offers
`wubu_hive_bytes(h, fmt)` and `wubu_hive_slots_that_fit(budget, lay, fmt, ...)`. Moving the hive to i4
would free **≈1.10 GiB** — more than the 1.02 GB currently spilling — so the weights would become
device-resident with room to spare. That is the highest-value packing win available, and it is a real
change (the upload packer and the GEMM dequant must agree on the format), not a switch.

### `C:/HOT/cache/ref_default.bin` is an orphan — the gate it backs cannot be re-run

- Header is `(uint32 47936, uint32 24)` followed by 1,150,464 floats; 47936 = 4×11984.
- **No binary in `build/` contains the string `ref_default`; no source file references it** except a
  comment in `h3vk2_safetensors_v2.c`. Nothing in the repo writes it either.
- Therefore "cos 1.000000000 / maxabs 0.000e+00 vs ref_default.bin" is not reproducible from this
  tree: the producer was never kept and the consumer is not in the repo. Per this project's own rule
  — *a reference the producer cannot reproduce is dead* — that number is withdrawn as evidence. The
  only in-tree falsifiable gate is `H3_WIDEN_PARITY` (GPU-widened weights vs the safetensors F32
  source, element by element); parity claims must cite it or a committed producer.
