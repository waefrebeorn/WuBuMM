# WuBuMM Workflows — local rig and portable (GitHub)

Two audiences, one codebase.

- **Us (this machine):** an RTX 2080 SUPER with 8 GB VRAM, 64 GB RAM, one NVMe SSD (C:) and
  two 2 TB HDDs (D:, E:). Every tuning decision below is measured on this box.
- **Everyone else (GitHub):** unknown GPU, unknown disk layout, unknown OS paths. The repo must
  build and gate correctly there **without** any of our local shortcuts.

The rule that keeps both true: **local optimisations are opt-in and measurable; portable
behaviour is the default.**

---

## 1. Machine profile (measured, not assumed)

| Fact | Value | How it was measured |
|---|---|---|
| GPU | RTX 2080 SUPER (TU104), 8 GB | `vulkaninfo --summary` |
| Peak INT8 tensor | 178.4 TOPS | NVIDIA TU104 tables |
| Peak INT4 tensor | 356.8 TOPS | same |
| C: | WD_BLACK SN770 500 GB NVMe | 2.3 GB/s read |
| D:, E: | MB2000GCWDA 2 TB SATA HDD | 152 MB/s read, 115 MB/s write |
| RAM | 64 GB | `Win32_ComputerSystem` |
| Vulkan | 1.4.351, driver 617.42, `VK_KHR_cooperative_matrix` + `VK_KHR_shader_integer_dot_product` | `vulkaninfo` |

**Consequence:** 15x sequential gap SSD:HDD. Reads are free on the SSD; writes cost endurance.

---

## 2. Disk residency policy — one-way placement, no churn

A file is written to C: **at most once**, then it lives there. No stage/unstage cycles, no
"copy in, run, delete". Re-reading costs the SSD nothing; re-copying burns its endurance.

- **C: (SSD) — random I/O and the hot path.** `build/` trees and `.obj/.pdb`, Vulkan pipeline
  cache, tile/gate dumps, venvs, `%TEMP%`, and any model we run routinely (chosen once).
- **D: (HDD) — cold, sequential, write-heavy at rest.** datasets, media, archives, output
  `.bin`/`.mp4`, logs, and models not currently in rotation.
- **Never** shuttle a checkpoint between drives per run. Promotion to C: is a one-time,
  recorded decision.

Corollary for OBS: record to C: and archive to D:. A 115 MB/s HDD write ceiling looks exactly
like an encoder problem when it is a disk problem.

---

## 3. What is portable vs what is local

**Portable (must work on any machine, and is what GitHub gets):**

- Weights are passed by **argument or env var**; no absolute paths anywhere in `src/`.
- Shaders: `src/vulkan/*.spv` are vendored and are the build input. A module may only be
  recompiled by a recipe that reproduces the committed bytes exactly
  (`knowledge/wubumm/SHADER_PROVENANCE.md`).
- Correctness is a **hash gate**, not an opinion:
  - default (`H3_NBLOCKS=3 H3_RESIDENT_IMAGE=1 H3_R2X=1`) → `a2f7fd129f165975995d1b5f907e9b4e`
  - `H3_NBLOCKS=1` → `c02f3faf5215050ccc4798251b3d8cd4`
- Any GPU without the local fast paths must still run, slower, with the same bytes.

**Local (opt-in, documented, never a default):**

- `build_tiled.bat <TILE> <ROWS> <K> <SUFFIX>` tile geometry tuned for 8 GB VRAM.
- `H3_*` env knobs: `H3_GEMM_F16`, `H3_GEMM_KERNEL/TILE/F32IN`, `H3_PIN*`, `H3_R2X`,
  `H3_CUDA_ATTN`, `H3_SYNC_STAGES`, `H3_TIMING`.
- Pipeline cache blob (2312 KB) — regenerable, machine-specific, never committed.
- INT8 checkpoints (`*_i8.safetensors`) built for this rig's VRAM budget.

**The leak test before every push:** `grep -rn "C:\\\\Users" src/ tools/` must be empty, and no
new file may assume C:/D:/E: exists.

---

## 4. Workflows

### 4.1 Build
```
build_tiled.bat 32 16 28 _g16          # writes build\h3vk2_pi_tiled_g16.exe
```
Read the exit code, never grep for success: `0` = ok, `124` = timeout, `139` = segfault.
Rebuild only what changed; the whole engine should relink in ~1–2 min.

### 4.2 Correctness gate (before any claim of "works")
```
H3_NBLOCKS=1 H3_TIMING=1 ./build/h3vk2_pi_tiled_g16.exe <weights> 1 /d/_gate.bin
md5sum /d/_gate.bin        # must equal c02f3faf5215050ccc4798251b3d8cd4
```
No runtime artifact = not verified. "It compiles" is not evidence.

### 4.3 Benchmark
One engine instance at a time. Record `cum` from `H3_TIMING`, not wall clock, and never quote a
number measured on a crashed run (this has bitten us: a "1.75x faster" claim that was the
cumulative clock of a segfault).

### 4.4 Porting a kernel (the C11 path)
1. Pick a Python reference file, read it fully.
2. Port to C11 with opaque structs and minimal includes; no god headers, no monolithic files.
3. Gate against the reference with cosine ≥ 0.999, byte-identical where the reference is exact.
4. Only then wire it behind the engine entry point.

### 4.5 Moving assets (this is where we have destroyed things)
- Use Explorer cut/paste, or `robocopy` with **native** paths (`D:\x`, never `/d/x`), `/XJ`,
  `/R:3 /W:5`, and a log **outside** the source tree.
- `rc=16` means *nothing was copied*. `rc=1` means files copied successfully.
- Verify by artifact (executables present, file counts equal), then leave a junction at the old
  path so scripts keep resolving.
- Never start a move while another is running; never write a log into the directory being moved.

### 4.6 Commit and push
- Every claim in a commit message carries its evidence (hash, ms, byte count).
- Retractions are committed too — a corrected number is more valuable than a deleted claim.
- `git push` then verify refs are identical; do not report "pushed" without that check.

---

## 5. The DA standard applied locally

Claim → Verify (runtime artifact vs reference) → Risk → Mitigate. Tags: Verified / Partial /
Unchecked / Broken / DA Flag.

Hard-won rules from this rig:
- A bounded `%.63s` print fixed a real crash; deleting the diagnostic would not have.
- f16 GEMM is **not** faster here (20,989.6 vs 20,980.2 ms) and is **not** gate-faithful
  (`b9b1c1dc…` ≠ `c02f3faf…`). Do not re-adopt it on vibes.
- Our "INT8" kernels dequantise to float — they buy bandwidth, not tensor-core throughput.
  Real INT8 means `coopmat<int8_t>` with int32 accumulate.
- Never name a cause you have not measured. A shadow-copy explanation for missing disk space was
  invented once and was simply false.
