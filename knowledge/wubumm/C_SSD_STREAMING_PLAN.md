# C: as the SSD streaming drive — plan (2026-12-01)

## Hardware reality (measured, not assumed)

```
Disk 0: HDD 2 TB      Disk 1: HDD 2 TB      Disk 2: SSD 500 GB  → C: (465 GB usable)
```

**There is exactly one SSD, and it is C:.** D: and E: are spinning disks. Every "put the models on D:"
instinct is therefore wrong for *streaming* workloads: per-block weight streaming needs random-read
latency in the tens of microseconds, and an HDD delivers milliseconds. D: is right for cold archives
and sequential reads; C: is the only place a weight-streaming engine can live.

This is confirmed by the reference implementation: `h3-ncnn-vulkan` (in `reference/`) is built around
"automatic weight streaming" plus "tiled video VAE inference", benchmarked at a **14 GiB RAM budget**,
and its README explicitly says to *prepare a large SSD*. Its measured advantage is real:

```
minimax-h3 832x480, 124 frames, 14 GiB RAM budget
  stable-diffusion.cpp (vulkan)   375.59 s   (RTX 3060, DiT 2nd step)
  h3-ncnn-vulkan                  138.93 s   → 2.70x faster
  rough-mode 0..3 (RX 9060 XT)   30.97 → 23.96 s   → a further ~23% for quality trade
```

So the target architecture is: **SSD holds the streaming set, RAM holds the working set, VRAM holds the
current block.**

## Current C: occupancy (measured)

| Path | Size | Disposition |
|---|---|---|
| `C:\AI_NVMe` | 94.31 GB | **Primary target** — cold models → D:, hot streaming set stays |
| `C:\Users\eman5\AppData` | 70.25 GB | caches → D: via env vars + junctions |
| `C:\Windows\WinSxS` | 27.07 GB | not movable; DISM component cleanup |
| `C:\Program Files` | 26.21 GB | selective move + junction |
| `C:\ProgramData` | 24.58 GB | vendor caches → D: |
| `C:\Users\eman5\WuBuMM` | 19.88 GB | build artifacts; keep (dev tree) |
| `C:\Program Files (x86)` | 19.68 GB | selective move + junction |
| Temp + WU download | 5.90 GB | deleted 2026-12-01 (regenerable) |

C: free went 62 GB → 66 GB from the temp/WU clear alone.

## Plan, in order of value per risk

**1. Move the streaming set onto the SSD (executed).**
The 50-block INT8 export (18 GB) is being copied `D:\AI\cache\h3_q8_weights` →
`C:\AI_NVMe\stream\h3_q8_weights`. These are the files an mmap loader would page in per block, so they
are precisely what must live on the fast disk.

**2. Push the cold checkpoints to D: (frees ~40 GB).**
`C:\AI_NVMe\models\h3\minimax_h3_pi2step_f16.safetensors` is 40 GB of f16 weights whose only remaining
role is reconversion. It belongs on D: as an archive; the INT8 set is what runs.
Expected after: C: ≈ 88 GB free.

**3. Relocate application caches off C: (target ~40 GB).**
`AppData` is 70 GB. Caches are re-obtainable and path-configurable:
- `HF_HOME` → `D:\AI\cache\hf`
- `PIP_CACHE_DIR` / `UV_CACHE_DIR` → `D:\AI\cache\{pip,uv}`
- `%LOCALAPPDATA%\Packages` (UWP caches) → junction to D:
- browser/media caches → junctions
Directory junctions rather than deletion, per standing preference: nothing is lost, C: still loses bytes.

**4. DISM component cleanup (WinSxS).**
`DISM /Online /Cleanup-Image /StartComponentCleanup /ResetBase` — removes superseded component
versions. Typical recovery 3–8 GB. This is the one place deletion is correct: they are by definition
already-replaced copies.

**5. Selective Program Files relocation.**
Only for apps that tolerate a junction (games, standalone tools). Not for anything with a driver or
an installer that verifies its own path.

## Target end state

```
C: (500 GB SSD)  — streaming + working set
   18 GB   INT8 weight stream set (mmap, hot)
   32 GB   page file            ← currently ABSENT (commit limit == RAM), see below
  ~150 GB  free headroom
D: / E: (2 TB HDD each) — cold archive
   f16 checkpoints, datasets, exports, media
```

## Blocker worth fixing alongside this

`AutomaticManagedPagefile=False` and no page file exist, so **commit limit equals physical RAM
(63.9 GB)**. Any allocation spike fails outright instead of paging. With a streaming architecture that
is a live hazard: a page file is the difference between a slow frame and a dead process. Put it on C:
(SSD) at 32 GB, not on D: (HDD) where paging would be catastrophic for latency.

## Status correction (2026-12-01)

An earlier note claimed ~7x (29.8 s -> 4 s) from the INT8/mmap path. **That claim was wrong and is
withdrawn.** `h3vk2_i8.c` is a single-GEMM microbenchmark, not an engine:

```
dispatches inside the block loop : 1   (shader 24, Q GEMM only)
weight uploads inside the loop   : 2   (Q packed + Q scale)
file length                      : 232 lines
```

Its block loop contains one Q GEMM followed by the comment `/* ... (K, V, Out, FFN similar) */`.
The 4 s run therefore measured mmap + one-seventh of the per-block weight upload with **no
attention, no MLP, no output** -- it is not comparable to the 29.8 s full-loader baseline.

What that run *does* establish: the exported format is correct (all 50 blocks mmap, every scale file
reads full length), and INT8 pack+upload dispatches execute on the GPU.

### To get a valid number

Extend the benchmark to upload **all seven** weight groups per block (q, k, v, out, ffg, ff1, ff2 --
no compute required) and time 50 blocks against `535 ms x 50 = 29.8 s`. Only that comparison answers
whether mmap+INT8 halves the PCIe traffic in practice.

### Measured residency curve (verified on hardware)

`tools/bench_int8_stream.c` extended to keep N blocks resident and stream the remainder across S
steps. Weight movement only, so directly comparable to the 535 ms/block f16 baseline. 4-step takes,
all 50 blocks:

| resident | VRAM reported | total (init + 4 steps) | vs 535 ms baseline |
|---|---|---|---|
| 0 (stream all) | 0.00 GB | 40.61 s | 2.63x |
| 12 | 4.31 GB | 34.66 s | 3.09x |
| 16 | 5.75 GB | 32.46 s | 3.30x |
| 20 | 7.18 GB | 30.89 s | 3.46x |
| 24 | 8.62 GB claimed | 29.87 s | 3.58x |

Per-block streaming rate is unchanged by residency (203.2 ms/block at 12 vs 203.1 at 0), so residency
is free savings, and it compounds with step count -- which is why it matters for 4-step sampling.

**`nvidia-smi` during the resident=24 run: 7533 MiB used of 8192 MiB.** The 8.62 GB figure exceeds the
card, so the top of that range is spilling and cannot be used by a real engine: at 92% VRAM there is
no room left for activations, QKV buffers or attention workspace. Practical configuration for the real
engine is **16 resident blocks (5.75 GB)**, leaving ~2.4 GB for activations.

Cold vs warm matters too: the first pass over the 19.3 GB set measured 454.9 ms/block because the
pages were coming from the SSD; a warm OS page cache gives 203 ms/block. Any future benchmark must
state which of the two it measured.

## What this buys

The measured baseline we are attacking:

```
PHASE weights   ~535 ms/block × 50 = 29.8 s   (CPU dequant + f16 upload)
PHASE blocks                          1.2 s
```

INT8 upload halves PCIe traffic; mmap removes the read+copy; shader 27 does dequant on the GPU. If the
whole 29.8 s collapses toward the 1.2 s the blocks themselves cost, a 2-step take goes from 31 s to a
few seconds — which is what makes iterative 768p work possible at all.
