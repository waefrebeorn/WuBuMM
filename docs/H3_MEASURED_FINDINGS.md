# H3 measured findings — what is actually known, with numbers

Every claim here was produced by a run or a compile-verified artefact. Refutations are kept
deliberately: they cost the same GPU time as wins and they stop the same idea coming back.

---

## 1. Where the time goes (2 steps, 50 blocks, 944 tokens, D=128)

| stage | measured | notes |
|---|---|---|
| whole run | **62.4 s** | from 80.2 s at the start of the arc (−22.2%) |
| per block | 347 ms | 141 load+upload + 206 compute |
| GPU busy | **138/312 ms = 47%** | the other 53% is stall or idle |
| qknorm+rope | **30.8 ms** (of the 57 ms "attention" span) | half the span, not attention |
| attention kernel | **28.3 ms** at 0.90 TFLOPS | 25.6 GFLOP/block |
| qkv GEMM | 18 ms = 16.2 TFLOPS | 291 GFLOP (not 136 — that was MACs) |
| staging memcpy | 75 ms/block | 8 workers, ~10 GB/s |
| weight DMA | 66 ms/block | 770 MB at 13.2 GB/s link |

---

## 2. Wins, measured and gated

| fix | before → after | gain | gate |
|---|---|---|---|
| pipelined per-tensor upload | 70.2 → 67.9 s | −3.3% | byte-identical ✅ |
| f16 FFN weights | 67.9 → 62.4 s | −8.6% | cos 0.999893 ✅ |
| R2X prefetch staging | 62.8 → 62.0 s | −1.8% | byte-identical ✅ |
| **qknorm coalesced** | **33.5 → 0.32 ms/block** | **~100×** | cos ≥ 0.999 pending |
| attention, 16 rows/block | 28 → 24 ms | −14% | likely byte-identical, unverified |
| attention on tensor cores | 28.3 → **11.87 ms** | **2.36×** | cos ≥ 0.999 pending |

If qknorm and tensor-core attention both pass their gates: roughly **−4.4 s/run**, taking the
run to the high-50s before batching.

---

## 3. Refuted — do not retry without new evidence

| idea | what happened |
|---|---|
| dispatch batching | host cost is 2.0 ms/block = 0.16% of the run (L38) |
| two `vkQueueWaitIdle` drains | **0.04 ms each**; the whole 57 ms span is CUDA (L57) |
| GDS / cuFile | Linux-only in practice (L37 area) |
| GPU DMA from the page cache | `VK_ERROR_OUT_OF_DEVICE_MEMORY` on file views; works on heap at 6.18 GB/s (L42) |
| more overlap (copy engine) | 75% efficiency ceiling — the same 25% loss as R2X (L39, L43) |
| attention scoreboard: float4 loads | +3.7%, noise (L60) |
| attention scoreboard: ILP-8 chains | **slower** (L62) |
| attention: PV bank conflicts | real 4-way conflict, fixing it changed nothing (L64) |
| attention: occupancy 12%→25% | no change (L64) |
| attention: conflict-free stride 129 | **39% slower** (L64) |
| `turing-unlock` firmware | RTX 2080 Super fails at boot per the compatibility table (L51) |
| CFG removal | the engine has no CFG at all (L51) |
| Stream-K / split-K | 26,432 workgroups over 48 SMs — not tile-starved (L51) |

The attention scoreboard is the important one: **six hypotheses, five wrong**, and the only one
that worked (rows per block) was about *reuse volume*, not instruction scheduling. At 0.9
TFLOPS that kernel was not short of instructions per cycle — it was doing 6.39 GB of avoidable
K/V traffic.

---

## 4. Bugs found by auditing rather than timing

| bug | impact | status |
|---|---|---|
| `parse_dtype` tested `len==3` for the 2-char `"I8"` | every INT8 tensor parsed as F32 — silent garbage | fixed + exhaustive test |
| `bf16()` did a **numeric cast** of a bit pattern | bf16 `1.0` decoded to `1.065×10⁹`; 1 of 65,536 patterns right | fixed, 100% |
| `f16_to_f32` approximated 2⁻¹⁴ and double-negated inf | −inf returned **+1e30** | fixed, 100% |
| qknorm uncoalesced (thread per row, 512-byte lane stride) | 3.51 GB/s vs ~450 available | fixed behind a flag |

All conversions now pass exhaustively over all 65,536 f16 patterns and all bf16 patterns.

---

## 5. Constraints that bound the design

- **Residual stream must stay f32.** Published measurement on this model: residual and fc2
  peak near **5×10⁵** against fp16's 65,504 limit. Our block-0 peak measured **28,118**
  (2.33× headroom), but later blocks are unmeasured.
- **Turing has no BF16 hardware** — bf16 matmul is emulation while f16 hits tensor cores.
- **Consumer GeForce Turing runs FP32-accumulate tensor MMA at half rate.**
- **Weights are 6× a request**: 770 MB/block vs ~120 MB of activations, and we stream 77 GB
  per run for one request. Batching M is therefore the largest serving lever (−42% at B=2),
  ahead of INT8.
- **W8A8 cannot meet the cos ≥ 0.999 gate** (best SmoothQuant α = 0.99821); W8A16 can, and
  weights alone carry the byte win.
- **VAE decode is a separate binary, never timed**, and on 8 GB it may be the 150 s class
  rather than 13 s.

---

## 6. Harnesses built (all CPU-compiled, millisecond GPU bursts)

| harness | what it answers |
|---|---|
| `tests/test_f16_exhaustive.c` | all 65,536 f16/bf16 conversions vs IEEE |
| `tests/test_st_dtype.c` | the engine's own parser on a file we wrote |
| `tests/bench_attn_variants.cu` | attention variants: bit-compare then time |
| `tests/bench_wmma_qk.cu` | tensor-core QKᵀ in isolation |
| `tests/bench_wmma_attn.cu` | full tensor-core attention vs CPU f32 |
| `tools/i8_weight_error.py` | INT8 weight error on the real checkpoint |
| `tools/i8_alpha_sweep.py` | SmoothQuant α sweep against the gate |
| `tools/quantize_i8_weights.py` | INT8 overlay writer, byte-exact verified |
| `tools/spv2h.py` | SPIR-V → C header, round-trip verified |

None of these loads the 37 GB checkpoint, which is what makes sub-second GPU bursts possible
while the owner is streaming.

---

## 7. Share protocol (learned the hard way)

On WDDM, **any** CUDA work costs a context-switch tax regardless of kernel size — a 35 s
checkpoint-loading run lagged the owner's stream even though its kernels were milliseconds.
The tax follows *burst duration*, not load. Rules that worked afterwards:

1. Check `nvidia-smi --query-gpu=utilization.encoder` before and after every burst.
2. Keep bursts under a second; never load the checkpoint for a measurement.
3. Prefer a standalone harness with random device buffers over an engine run.
