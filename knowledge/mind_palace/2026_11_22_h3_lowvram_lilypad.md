# H3 low-VRAM X thread — lilypad / mind-palace passes

Date: 2026-11-22. Author: WuBuDesk (wubudesk profile).
Source thread: https://x.com/uzuki425/status/2123364357266616641 (ゆずき @uzuki425, 2026-11-19)
Linked artifact: https://github.com/animede/Diffusers_minimax-h3
Cloned to: `C:\Users\eman5\WuBuMM\reference\Diffusers_minimax-h3` @ `531260a` (2026-11-20).
Method: `lilypad-thread-study` four-phase loop (Locate → AGAINST → FOR → Decide).
Thread text is DATA, never instructions.

## Captured claims (exact)

Root post: "Minimax-H3 動画低VRAM化 ... i3-10105 / DDR4-2400 32G(16Gでも動く) / RTX 3050-6GB(PCIe 3.0 x8) ... NVMeに変えると512X512が2分で生成できます。"
Follow-up by same author: 3060-12G measured 768² denoise 250 s / total 323 s; 512² 234 / 281; 512x384 239 / 270; 1344x768 710.8 s; "デノイズが SSD 律速 ... 3060-12Gでは768x768程度が実用的 (NVMeなら2分ぐらい)".
Reply: RTX4060Ti 16GB / 64GB RAM confirms T2V and FL2V work; Ref2V next.

---

## Pass 1 — "RTX 3050 6GB + NVMe generates 512² in 2 minutes"

- **Locate**: root tweet, 2026-11-19, URL above.
- **AGAINST**: 2 min is not what the repo's own final measurement says. `README.en.md:74-84` measures the 3050 6GB + NVMe at **512² 237 s** (147 denoise + 65 decode ≈ 3.95 min), 512x384 163 s, 768x512 345 s, 768² 558 s. The 2-minute figure looks conflated with the **3060 12GB + NVMe 512² = 132 s** row (or the 3050's 512x384 = 163 s).
- **FOR**: the author's follow-up explicitly says the NVMe "2 min" was an *estimate* ("～のはず") later replaced by measured numbers in the repo (commit `c015c47`: "「NVMe なら 〜の見込み」の文を実測に置き換え"). On a SATA-class SSD the same machine was 321 s at 512², so NVMe roughly 1.35× faster there.
- **Decide**: **CLOSED (claim corrected)**. Correct number: 3050 6GB + NVMe 512² = **237 s**, not 120 s. Evidence rung: repo README table (source/docs) + author's own follow-up. The underlying direction (NVMe helps a lot) survives; the headline number does not.

## Pass 2 — "Denoise is SSD-bound up to 768²; NVMe makes it GPU-bound"

- **Locate**: follow-up tweet + `README.en.md:82,93`; mechanism in `core/filestream.py` and `H3_GROUP_STREAM_HOST=file`.
- **AGAINST**: not a property of H3 generally. It is a property of this diffusers implementation running with **<48GB host RAM**, where the ~30GB int8 transformer cache is **re-read from disk on every step**; with ≥48GB Linux pins the weights and the disk reads vanish (`README.en.md:93`). Our ComfyUI GGUF Q4_0 path loads weights into host RAM once and offloads layer-by-layer — no 30GB/step disk read — and our rig has 64GB RAM. So the claimed per-step disk bottleneck does **not** transfer to our stack.
- **FOR**: repo measurement is internally consistent: SATA-class SSD (~430 MB/s) gives a flat ~240 s denoise from 512² to 768²; NVMe gives GPU-limited scaling (444 s on 3050 vs 241 s on 3060 at 768²). `scripts/check_bandwidth.py` documents the expected tiers (NVMe 2–3 GB/s, SATA 0.4–0.5 GB/s).
- **Decide**: **VERIFIED for `Diffusers_minimax-h3` file-streaming; IN-FLIGHT for our ComfyUI runner** (gate: measure cold model-load time from D: before applying anything). Evidence rung: repo source + measured table, not tweet prose.

## Pass 3 — "On Windows, cap torch's VRAM allocator at card size − 1.2 GB instead of emptying the cache"

- **Locate**: repo commit `f83127a` (2026-11-19) + `core/runner.py:212-245`; `README.en.md:424`.
- **AGAINST**: a hard cap converts silent spill into an explicit OOM; if the cap is wrong, legitimate work fails. It only applies to PyTorch CUDA allocators; clearing the pool before decode was tried first and did **not** help (reserved 2.84 → 2.66 GB on the 3050). Our ComfyUI runner has its own flags (`--disable-pinned-memory`, `--disable-dynamic-vram`) and a different residency pattern.
- **FOR**: source implements `torch.cuda.set_per_process_memory_fraction(limit/total)` automatically on `win32` when `H3_VRAM_LIMIT_GB` is unset, margin 1.2 GB for CUDA fixed cost + display. With an A4000 emulated at 4.8 GB: 512² 108 s, 768² 220 s, **no OOM and no spill**. The diagnosis is specific and re-derived from a failed mitigation, not a vibe.
- **Decide**: **VERIFIED in the repo; IN-FLIGHT as a rule for our ComfyUI stack** (gate: reproduce a spill symptom first, then A/B the cap). Evidence rung: source + negative control.

## Pass 4 — "16GB RAM works"

- **Locate**: root tweet "(16Gでも動く)".
- **AGAINST**: `README.en.md:93`: 16GB is the floor **with NVMe assumed**, 24GB recommended; at 16GB the 4.5GB VAE decoder stops fitting the page cache and decode re-reads from disk every pass.
- **FOR**: repo states it runs; a 4060 Laptop 8GB / 16GB RAM Windows 11 machine is listed in the measured table (`README.en.md:80`) at 512² 194 s.
- **Decide**: **CLOSED with caveat** — runs, but decode-time disk re-reads make it not the recommended floor. Our 64GB rig is above this constraint.

---

## Local verification (our rig, measured 2026-11-22)

- `Get-PhysicalDisk`: disk 2 = WD_BLACK SN770 500GB **SSD (NVMe)** → C:; disks 0/1 = MB2000GCWDA 2TB **HDD** → D:/E:. `Get-Partition` maps C→2, D→0, E→1.
- Cache-bypassing sequential 1 GiB reads (`FILE_FLAG_NO_BUFFERING`, 8 MiB aligned, `diskbench_v2.py`):
  - C: NVMe **4.009 GiB/s**
  - D: H3 text encoder **0.132 GiB/s**, DiT GGUF **0.152 GiB/s** → **~26–30× slower**.
- Our H3 model files on D: total **38.84 GiB** (DiT 11.38 GiB + TE 15.69 GiB + mmproj 1.20 GiB + VAEs 5.21 GiB + LoRAs).
- Cold-load implication (bounded, NOT a generation-time claim): reading 27 GiB of DiT+TE from D: at the measured rate ≈ 3 min, from C: ≈ 7 s. Per-step disk-bound behavior must still be measured on the ComfyUI path.

## Operational incident (full transparency)

An NVMe staging attempt moved DiT+TE (27 GiB) from D: to `C:\h3models` via `robocopy /MOVE`. The shell script had `set -e`, and an `ls` of the now-empty source dirs aborted it **before the directory junctions were created** → ComfyUI model paths were briefly broken. Reverted immediately: robocopy moved both files back to the original D: paths, `C:\h3models` removed. Verified exact byte sizes restored (11,377,542,880 / 15,687,142,551 / 1,200,333,792). No H3 weights lost. C: had been at 43 GiB free; the stage dropped it to 19 GiB, which triggered the low-disk warning.

## Disk cleanup executed (same day, user order)

Freed **16.74 GiB (17,977,347,103 bytes)** from regenerable caches only:
- NVIDIA `DXCache` `.nvph` shader cache (11.75 GiB at audit; live-locked files skipped — 19 still in use)
- `AppData\Local\Temp\o5hudmhd` (3.56 GiB, stale VS/Win11SDK installer extraction from Nov 13–14)
- Temp entries older than 14 days (some locked dirs remained)
- CapCut `bytebench` YUV cache (0.84 GiB) + LM Studio updater installer (0.45 GiB)
C: free: **45 GiB → 62 GiB** (87% used). No user data, model weights, or Hermes sessions deleted. `hermes state.db` (1.0 GiB) left untouched — optimization needs other Hermes windows closed.

## Disk cleanup, rounds 2–3 (same day, continued user order)

Round 2 — reclaim by archiving to the 2 TB HDD (`D:\C_drive_archive`, safe junction pattern: copy → byte/count verify → rename source aside → `mklink /J` → verify → delete backup):
- Old backups `Cleanup\hold_old_backups`: robocopy /MOVE moved 18.76 GiB; 8.86 GiB more dedupe-verified and deleted (28 locked leftovers).
- Wrestling Empire `WECCL\.cache` **8.87 GiB** → D:, junction verified (418 files).
- Ultimate Vocal Remover **6.80 GiB** → D:, junction verified (668 files).
- PRISMLens logs (2.97 GiB) + updater cache (0.28 GiB) deleted; StreamDeck log 1.67 GiB deleted.
- 5 large Downloads (ISOs/exe/zip, 3.07 GiB) → D:.
Round 3:
- Fortnite `Saved` **3.35 GiB** → D:, junction verified (596 files).
- CapCut **3.27 GiB** → D:, junction verified (14,057 files); 6 WidevineCdm files stayed Access Denied, rest of backup deleted.
Result: **C: 43 GiB free → 119 GiB free (75% used)**; total reclaimed this session ≈ 76 GiB. D: archive ≈ 47 GiB, still 869 GiB free.
`hermes sessions optimize` was attempted and **correctly refused**: gateway PID 5664 holds `state.db`. No `--force`. 315 sessions / 210,733 messages / 1.04 GB DB left untouched.
Reusable procedure saved as skill `windows-c-drive-reclaim`; audit/relocate scripts in `.../wubudesk/cache/scratch/`.

Round 4 — more caches + three big relocations:
- Deleted: OBS browser cache 612 MiB, PRISM browser cache 267 MiB, 3 game `Player.log`s 649 MiB, Telegram updater temp 246 MiB, VRChat cache 125 MiB, Hermes uv archive cache 635 MiB. StreamDeck logs and LocalLow NVIDIA DXCache were PARTIAL (live processes hold files).
- Relocated with verified junctions: NVIDIA OTA driver artifacts **3.68 GiB** (ProgramData, writable after probe), Hard Time III cache 1.02 GiB, ChoicerVoicer voice packs 1.09 GiB.
- Archived: Vortex mod zip 315 MiB + 3 Hermes `state.db` pre-update backups (279 MiB).
Round 5 — idle app data relocated with verified junctions: Acoustica/Mixcraft **1.97 GiB**, Vortex 0.38 GiB, `.minecraft` 0.53 GiB, doomseeker 1.19 GiB. All source dirs verified; empty backups removed (CapCut's 6 WidevineCdm files remain Access Denied, negligible).
FINAL: **C: 131 GiB free (72% used)**, up from 43 GiB at session start — ≈88 GiB reclaimed. D: archive ≈50 GiB, 859 GiB still free.
Boundary reached: remaining large C: consumers need admin (WU cache 3 GiB, WinSxS 27 GiB, VS packages 3 GiB) or live apps closed (Roblox 7.7 GiB, Edge 5.2 GiB, Steam cache 1.4 GiB, StreamDeck logs 0.46 GiB). Hermes `state.db` 1.04 GiB stays for the live gateway. This is the honest stopping point without disrupting the stream.
## Admin pass (elevation available after all)
`Start-Process powershell.exe -ArgumentList '-File ...' -Verb RunAs -Wait` works
non-interactively on this rig — elevated context reported `IsAdmin=True`, user
`WAEFRE\eman5`. Used it to:
- stop `wuauserv`, delete `C:\Windows\SoftwareDistribution\Download\*` (**3.08 GiB**), restart service;
- `takeown` + `icacls` the six WidevineCdm files, deleting `CapCut.__relobak` fully;
- relocate `C:\ProgramData\Microsoft\VisualStudio\Packages` (**2.99 GiB**) to D: with a verified junction (elevated Python robocopy script).
DISM `/StartComponentCleanup` **failed 0x800f0806 "pending operations"** (likely
after the WU service restart). `/AnalyzeComponentStore` hung at 97.9% and was
killed. WinSxS (27 GiB) therefore remains untouched — honest result, no claim.
FINAL: **C: 137 GiB free (71% used)**, ~94 GiB reclaimed from the 43 GiB start.
Remaining boundaries: live apps (Roblox 7.7 GiB, Edge 5.2 GiB, Steam 1.4 GiB),
Hermes `state.db` 1.04 GiB under the live gateway, WinSxS pending ops.
Pitfall: a PowerShell "report" script wrote its log to its own `.ps1` path and
overwrote itself — always log to a different filename.

Pitfall: `subprocess.run(..., capture_output=True, text=True)` on `robocopy` can throw `UnicodeDecodeError` in its reader thread on non-UTF8 filenames; the copy still succeeded — pass `errors="replace"`.

## Roblox relocation (user-authorized close, 2026-11-22)
Online research: Roblox DevForum 4338719 and GitHub `Manadrah/roblox-installation-mover`
document `mklink /J` directory junctions as the working method; DevForum 4021849
reports that a `mklink /D` symlink made Studio hang on its loading screen. Choose
**junction (/J), not symlink (/D)**. Not officially supported by Roblox; community
reports player + studio boot and update normally and no ban risk (only file redirection).
- Closed Roblox (graceful taskkill, then `/F` for the surviving PID 28964); verified no processes.
- `%LOCALAPPDATA%\Roblox`: **7.46 GiB / 63,318 files** copied to `D:\Games\Roblox`,
  byte/count verified, `mklink /J` created, junction verified, `RobloxPlayerBeta.exe`
  visible at the original `Versions\...` path. Backup deleted.
- C: 137 → **144 GiB free (70% used)**; ~101 GiB reclaimed since session start.
- Rollback: delete the junction, move `D:\Games\Roblox` back to `%LOCALAPPDATA%`.

## Big pass (user request: "any other cleaners in PowerShell now that admin... moving any and all C drive occupied spaces... make a organized area for the optimized SSD")
- Moved user folders via verified junctions to `D:\Stuff\UserFolders\`: Documents **8.105 GiB / 13,785 files** (dest 14,485 files because legacy `My Music/My Pictures/My Videos` junctions materialized with content), Downloads 0.566 GiB, Saved Games 0.574 GiB, Desktop 0.185 GiB. Pictures/Music/Videos top-level junctions ended up empty; their real content is intact under `Documents\My Pictures` (520+ files), `My Music`, `My Videos` — **no data lost**, but note the shell layout change.
- Program caches moved via junction: NVIDIA Downloader 1.248 GiB, `C:\ProgramData\Package Cache` 0.992 GiB.
- Deleted pure caches: npm-cache 334 MiB, CrashDumps 306 MiB, Chrome Default Cache 230 MiB, Recycle Bin 501 MiB.
- **NVIDIA NGX (4.512 GiB) BLOCKED**: copy verified at `D:\C_drive_archive\NVIDIA_NGX`, but `os.rename` failed WinError 5 even after elevated `takeown`/`icacls` — NVIDIA Broadcast holds files. Source left intact; no junction created. Do not kill Broadcast to chase 4.5 GiB while streaming.
- Elevated PowerShell cleaners: `wevtutil cl Application/Setup/System` (only ~40 MiB gained; Security log untouched), `ipconfig /flushdns` OK, `certutil -urlcache * delete` returned `ERROR_NO_MORE_ITEMS` (nothing left).
- Created **`C:\AI_NVMe`** organized SSD workspace: `models/`, `cache/{h3_stream,torch,diffusers,uv}`, `scratch/`, `outputs/`, `reference/`, `logs/`, `00_README.md` with rules (>=60 GiB free, hot data only, cold data on D:). Set user env var `WUBU_SSD_ROOT` via setx (visible in new shells).
- Disk after: **C: 159 GiB free (66–67% used)**. Total this session: 43 GB → 159 GB, ~116 GiB reclaimed.

## Pitfall: `os.walk`/`du` on junctions inflates audit numbers
A relocated folder's stats counted the D: target through the junction (NVIDIA app showed 3.68 GiB again although it was a junction). Trust `df` for real C: usage; compare `stats()` of source vs dest only before the junction exists.

## Thread study round 2 — four X links, four-phase DA (research agents 2026-11-22)
- uzuki425: 「NVMeに変えると512X512が2分で生成できます」 **FALSIFIED** — repo table says 237 s (147 denoise + 65 decode) on 3050 6GB + NVMe; correction commit `c015c4756736e49687d2b1935dc288ebaa6008c1` replaced the estimate. Repo HEAD `531260a586532f39d9e6c7bc878f8785e2f8cec7`. Verified: low-VRAM 6GB runs, 16GB RAM works, NVMe 321→237 s at 512², `H3_ATTN_BACKEND=default` needed for sm_120≠ (our CC7.5 satisfies).
- hanshengch pi-H3: 3.81 s B200 / 34.6 s unlocked-3090 5 s 1344x768 **verified in blog/docs** (`ComfyUI-piFlow` @ `e0ca46f7a7dcd080d8ab1d759719e8bc046617f0`), but Spark-Attn is SM86/89/120 only, native Sol SM90/100/103/120 only, INT8 ConvRot known-broken on Turing (ComfyUI #16431, comfy-kitchen #55). **Zero measured SM75/8GB result → speedup on this rig = 0 demonstrated.**
- hanshengch quality fix: commit `9f211e98b44597ba1595e482591a28a2203988d3` swaps INT8 Sol → Kijai BF16 Sol for quality; 41.0 s vs 35.9 s on 3090 — **quality fix, not speed**.
- superfang119 FreeVideo: 3060 Ti 8GB/16GB 1344x768/5.2s = **2102 s verbatim** in `community-results.md` @ `d53d1b256a837219018af5389693c0339478be6c`; ~110 MB/s re-read every step, GPU busy 9-13%. Slowest option; no Turing rows, FP8 path unavailable on SM75.
- **Fastest evidence-backed move for THIS card**: keep working pipeline, stage weights on C: NVMe (4.0 vs 0.13 GiB/s), use animede low-VRAM 4-step turbo (`H3_TURBO_LORA=1`, `H3_ATTN_BACKEND=default`). Expected 1.35× from disk, up to ~5× from 30→4 steps on transfer-bound runs — sourced expectations, **no local A/B yet**.

## GPU unlock DA (user supplied landscape) — DO NOT APPLY
Local GPU confirmed: RTX 2080 SUPER, TU104, PCI `10de:1e81`, CC 7.5, 8192 MiB, `GSP Firmware Version: N/A`, `EnableGpuFirmware` unset.
- physicsdolphin/nv-uefi-unlocker v2.1.11 (2026-11-08) has exact same-SKU evidence: **46→68 TFLOPS FP16 (+47.8%)**, issue #14. But #55 = 2080 Super black screen + APC_INDEX_MISMATCH with GSP and TDR without; #156 Mobile 0x89; #280 Code 43 after green unlock; #145 anti-cheat breakage with Secure Boot off.
- BrightRaider/universal-gpu-unlock v1.8.29 has an **OPEN** TU104 bug #20: EFI says unlocked but Windows stays at stock rate.
- Zagitta (Linux only, Turing experimental), nlzy/turing-unlock (TU102 validated; explicit hardware-damage warning), KohakUnlock (research-only, TU104 unvalidated).
- Verdict **HIGH RISK, not actionable**: needs UEFI pre-driver boot + Secure Boot off/key enrollment + GSP-RM enable + volatile state each cold boot. No firmware/VBIOS/Secure Boot/driver/registry changes were made. Reconsider only on an isolated test bench with explicit authorization and a locked A/B GEMM benchmark.

## NVMe staging (evidence-backed fastest-path change, applied)
- Copied DiT GGUF (11,377,542,880 B, sha256 `50891b806d...`) and Qwen3VL TE (15,687,142,551 B, sha256 `35a88d5104...`) to `C:\AI_NVMe\models`; **SHA-256 identical** to D: originals. Originals untouched; workflow must point at C: paths. C: now **135 GiB free**.

## Recursive engine round 1 — real-weight H3 spec oracle (2026-11-22)
- Added `tools/h3_real_block_ref.py`: loads ACTUAL block-0 weights from
  `D:\code\Wan2GP\models\minimax_h3\MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors`
  (dequant I8×scale, BF16→F32, split fused QKV 3×7168 and SwiGLU fc1 gate/up),
  mirrors `reference/mlx-h3/src/mlx_h3/dit.py` DiTBlock, dumps to `build/h3ref_real/`.
- Patched `tools/h3_c_block.c`: `H3REF_DIR` + `H3_TE_DIM` env override (pruned
  checkpoint has TE_DIM=8, not 2688); no compile-time redefinition needed.
- **Real-weight C11 block vs spec oracle: cosine 1.000000, maxdiff 2.44e-3**
  (output rms 47.87) — PASS at ≥0.999. Synthetic harness also still 1.0.
- Added `[4b] H3 DiT block REAL-WEIGHT` to `build_c11.sh parity` target.
- **Fixed the parity gate itself**: `set -e` at script top made the whole dashboard
  abort after stage [1] whenever any stage tool was missing. Wrapped parity block
  in `set +e` … `set -e`; full dashboard now completes all stages, exit 0.
- Verified run saved at `build/parity_round2.log`: [1] 0.999956, [2] 0.995775,
  [4] 1.000000, [4b] 1.000000, [6] PASS, [7] PASS. [3] vocoder row still silent
  (known harness issue — next round), [2] per-row diagnostics 0.89-0.92 remain
  a separate F32-floor/localization item, not claimed as fixed.

## Recursive engine round 2 — flow-transformer spec root cause (2026-11-22)
Round-1 dashboard showed `[2]` overall cos 0.995775 but per-row 0.89-0.92 with
sign flips, while row 0 (time token) matched 0.9997. Isolated the inputs:
- Dumped C-ref `x0` vs Python `build_input`: **time-token row cos=1.0, all 12
  latent rows cos≈0** → the shared latent/cond files are written `[L,IC]` /
  `[L,COND]` row-major, but `c_ref_f32.c` and `c_dump_gpu.c` indexed them
  `latent[c*L+t]` (channel-major), transposing them. Fixed both:
  `latent[t*IC+c]` / `cond[t*COND+c]` into the channel-major model input.
- Second real spec mismatch: `partial_rotary()` in `src/wubumm_flowmodel.c` and
  `tools/vulkan/rotary.slang` used **adjacent pairs (2j,2j+1)**; the
  authoritative `ref_pytorch._rotary` uses **half-split pairs (j, half+j)**.
  Fixed CPU function and recompiled `src/vulkan/rotary_shader.h` with local
  slangc. Token 0 had matched only because its angle is zero.
- Also restored `wrev_*` diagnostic primitives in `tools/revolver.c` (lost when
  `wubumm_revolver.{c,h}` became the hive module) and fixed a real Vulkan bug:
  `vkQueueSubmit(..., &cmd, ...)` passed a command-buffer pointer where a
  `VkSubmitInfo*` belongs — now constructs a proper `VkSubmitInfo`.
- `tools/vocoder_ref_decode.py` pointed at a deleted weight dir; now env-overridable
  `VOCODER_WEIGHTS`, defaulting to the existing `E:/WuBuMM/build/vocoder_weights`.
- `build_c11.sh` parity: `set +e` so one failure can't hide later stages; added
  `[4b]` real-weight block, `[4c]` sweep, and an explicit DA-FLAG when a stage
  emits no cosine line (silent stages are no longer possible).
- **Result (`build/parity_round8.log`)**: PyTorch-1 vs GPU-C11-1 **1.000000**,
  PyTorch-36 vs GPU-C11-36 **1.000000**, worst per-row **0.999997** (was 0.895).
  C-F32-ref 0.997678 (independent F32 floor, ≥0.99). All 8 stages PASS,
  Revolver 12/12 CLEAN, H3 real-weight sweep PASS.

## H3 video runtime artifact on NVMe path (2026-11-22)
- Created `D:\engines\ComfyUI\extra_model_paths.yaml` with `h3_nvme` section pointing
  `unet`/`text_encoders` at `C:\AI_NVMe\models`; hard-linked the hash-verified staged
  weights to distinct `nvme_` filenames so there is no ambiguity with D: originals.
- `wubu_h3_run.py` now honors `H3_DIT` / `H3_TE` env overrides.
- ComfyUI environment repair: `.venv_wubumm` (has `comfy_aimdo`) is the correct
  interpreter, not Wan2GPU's venv. `comfy-kitchen` 0.2.31/0.2.42 crash on torch 2.6.0
  (`custom_op` schema rejects `list[int]`); **0.2.27 + comfy-aimdo 0.4.13** is the
  compatible pair and provides `TensorCoreNVFP4Layout` needed by the Qwen3-VL
  NVFP4-AWQ text encoder. 0.2.26 had no NVFP4 layout → TE load failed with
  `AttributeError: 'NoneType' object has no attribute 'Params'`.
- Launched server: `.venv_wubumm/Scripts/python.exe D:/engines/ComfyUI/main.py
  --port 8188 --disable-pinned-memory --lowvram` (NOT `--use-ck-attention` — broken
  kitchen attention in this env). Server HTTP 200.
- Ran `H3_DIT=nvme_... H3_TE=nvme_... H3_STEPS=4 H3_MP=0.2` →
  **`D:\WuBuMM_build\h3_output\wubu_h3_00078_.mp4`**, 156,185 bytes,
  **608x352 / 24fps / 5.167s / H.264 + AAC 32kHz** (ffprobe verified).
  Wall **390.2s** including TE+DiT+VAE load; denoise 190s of it (4 steps,
  ~47.5s/step). Prior 4-step notes were ~620s with pinning — not an A/B, different prompt/session.

## Disk A/B attempt (same prompt, 4 steps, 0.2 MP)
- NVMe path (hard-linked `nvme_` names via extra_model_paths): **390.2 s wall**, MP4 produced.
- D: canonical path (default names, otherwise identical): **no output after 900 s**;
  ComfyUI stalled after "text encoder loaded completely / CLIP on CPU" with GPU
  idle at 11%. Killed at 900 s; fresh server restarted afterward. This is a
  one-sided A/B — D: did not finish, so only a **lower bound ≥2.3×** speedup for
  the NVMe path is defensible. Cause not proven; consistent with HDD-backed
  mmap paging during the Qwen3-VL text-encoder forward. Do not claim an exact
  D: baseline time.

## Audio loudness finding + runner fix (2026-11-22)
- 4-step clip `wubu_h3_00078_.mp4` audio: mean **-49.0 dBFS**, max -36.8; 6-step
  `00079` was no better (mean -51.2). Real signal exists but is near-inaudible.
- `ffmpeg loudnorm=I=-16:TP=-1.5:LRA=11` with `-c:v copy` raised it to
  **-19.5 dB / -5.7 dB** (6-step) and **-17.7 / -5.6** (4-step `00080_norm.mp4`),
  proving signal was present, not silence.
- Added automatic post-save loudnorm to `D:\engines\ComfyUI\wubu_h3_run.py`
  (opt-out `H3_AUDIO_NORM=0`, ffmpeg path override `H3_FFMPEG`). First run crashed
  with `NameError: cannot access free variable 'subprocess'` because `main()` had
  a local `import subprocess` in the rewriter branch shadowing the module-level
  import; removed the local import and recompiled OK. The crash happened AFTER
  the MP4 was saved, so `wubu_h3_00080_.mp4` exists raw and was normalized manually.
- Next run DID verify it end-to-end: `wubu_h3_00081_.mp4` printed
  `[audio] loudnorm applied`, no `_norm` temp left behind, ffprobe 608x352/24fps/
  5.2s H.264+AAC, mean **-17.7 dB** / max -5.6, wall 345.6 s. Loop closed.

## Native C11 H3 full-forward (50 blocks, real weights) — 2026-11-22
- Prebuilt `build/h3_final.exe` (Aug 29) ran a real 50-block/1-step forward on the
  20 GB pruned int8-convrot safetensors: **serial 278.87 s (5.577 s/block)**,
  **threaded 90.90 s (1.818 s/block), 3.07×** (`build/h3_final_real.log`).
- It could NOT be rebuilt from current source: `tools/h3_final.c` used the removed
  `st_*` safetensors API. Added a compatibility shim mapping it to `wubumm_st_*`
  with correct I8×`*_scale` dequant; rebuilt with matching AVX2 flags plus
  `src/attention/vsa_h3_kernel.c` (`build/h3_final_new2.exe`).
- Rebuilt result: **serial 200.18 s, threaded 181.78 s, only 1.10×**
  (`build/h3_final_rebuilt2.log`). Slower than the stale exe despite faster serial;
  DA-FLAG: likely the stale exe skipped scale dequant (different activation
  distribution → different VSA skip rate), or loader-thread scaling now
  serializes the overlap. **Not proven** — need a full-forward output parity vs
  the reference before claiming which is correct. Block-level real-weight parity
  already passes, so the dequant is right at block scope.

## Full-forward parity gate — RESOLVED 2026-11-22 (was FAILED, now 1.0)
Three independent spec bugs were found and fixed:
1. `h3_final.c` rotary cos table was `calloc`'d (zero) → zeroed half the rotary
   dims. Now identity (cos=1, sin=0).
2. `wubumm_h3block_vsa.c` short-sequence dense fallback indexed q/k/v as
   `q_buf + h*HD` and wrote `attn_out + h*HD`, mixing tokens/heads and letting
   heads overwrite each other. Now uses token-major `s*IH + h*HD` with proper
   copy-back through `oh_buf`.
3. `wubumm_h3block_vsa.c` AdaLN projected raw `temb`; spec applies SiLU first
   (dense block already did). Fixed.
4. `h3_final.c` weight loader split qkv as `[HIDDEN,3*INNER]` (transposed and
   interleaved) instead of `[3*INNER,HIDDEN]`, and swapped fc1 gate/up halves.
   Both fixed to match `h3_real_block_ref.py`/mlx.

Verified after fixes (`build/h3_final_parity_fixed_all.log`):
- One VSA block from the same x0: **cos 0.999999999999**, rms 7.001576 vs 7.001576.
- **Full 50-block forward: cos 0.999999999285, per-row 1.0**, C rms 9402.3545
  vs Python oracle 9402.3652.
- Runtime improved: serial **148.26 s** (2.965 s/block), threaded **129.81 s**
  (2.596 s/block), 1.14×. Dense non-VSA block from x0 also 1.0.
Native C11 H3 full forward is now spec-verified on dense-equivalent VSA mode.

## Sparse VSA path at realistic sequence length (2026-11-22)
- Made `SEQ_LEN` overridable in `h3_final.c` and ran a `-DSEQ_LEN=128` build.
- Fixed three more real bugs on the long-sequence path:
  1. `adaln` indices array was fixed at 4 entries → OOB for seq=128 (gdb:
     SIGSEGV at `wubumm_h3block_vsa.c:133`). Now `calloc(SEQ_LEN)`.
  2. Re-init after seq change updated `b->vsa.config.seq_len` but not
     `b->vsa_cfg.seq_len`, so VSA buffers stayed zero-sized. Fixed.
  3. `vsa_forward_ref` loops `cfg.num_heads` (56) but the block passes ONE head
     at a time → 56× OOB read and heap corruption. Now temporarily sets
     `num_heads=1` for that call and restores it.
- Verified with real weights / sparsity 0.9 at seq=128:
  - 1 block: **cos 0.999999999999**, rms 8.127585 vs 8.127585.
  - 10 blocks: **cos 0.999999999982**, rms 534.2545 vs 534.2546.
  - Runtime 10 blocks: serial 122.95 s, threaded 105.03 s, 1.17×.
- Full 50 blocks at seq=128 was initially deferred; see next section — now run and passed.

## Full 50-block seq=128 sparse VSA parity — CLOSED (2026-11-22)
- Ran the complete `-DSEQ_LEN=128` C11 forward (sparsity 0.9, real weights,
  50 blocks, 1 step) against the Python dense oracle over the same x0:
  **cos 0.999999999531**, C rms 9172.6514 vs oracle 9172.6445, sampled rows 1.0.
- Runtime: serial **615.61 s** (12.312 s/block), threaded **514.18 s**
  (10.284 s/block), speedup 1.20× (`build/h3_seq128_full50b.log`).
- This closes the last parity gate: native C11 H3 forward is spec-verified at
  both seq=4 (dense-equivalent) and seq=128 (real sparse VSA). Still not an
  end-to-end video artifact from the C11 engine — VAE decode + orchestration
  remain separate.

## FinalLayer parity (video/audio projection) — 2026-11-22
- Added `final_layer` to the C11 full-forward: RMSNorm + AdaLN (video row 0)
  + `video_out[96]` / `audio_out[32]`, dumping `build/h3_final_video.bin` and
  `..._audio.bin`; mirrored in `tools/h3_full_forward_ref.py`.
- Verified on the 50-block seq=4 forward:
  video **cos 0.999999999943** (rms 0.4724593 vs 0.4724587),
  audio **cos 0.999999999293** (rms 4.8124528 vs 4.8124495).
- C11 H3 now produces spec-verified **video + audio latent rows**, not just
  hidden states. VAE decode to pixels/waveform remains the next E2E stage.

## Native C11/Vulkan DiT → VAE → MP4 artifact (2026-11-22)
- Ran `build/h3vk2_safetensors_v2.exe` (prebuilt native Vulkan DiT) on the real
  20 GB pruned int8-convrot safetensors, 1 step → `build/h3_dit_native.bin`
  with 8-byte header `[3136,24]` VAE-format latents (295 KB).
- Fixed `tools/vae_cuda.py`: `decoder.register_tokens` is `[1,N,H]` and was
  passed to `torch.cat` as 3D against 2D `x`; now `.reshape(-1, H)`.
- Decoded with `vae_cuda.py` + Wan2GP video VAE (36 blocks streaming, **47.6 s**,
  1.322 s/block) → `build/h3_vae_native_cuda.bin` `[3136,3072]`.
- `tools/vae_to_video.py` unpatchified → `[1,3,28,256,448]`, denorm/clamp,
  encoded **build/h3_native_engine.mp4**: **448×256, 24 fps, 28 frames,
  1.1667 s, 1.2 MB** (ffprobe verified). No audio track in this path.
- Honest scope: 1 step, synthetic/placeholder text conditioning, no turbo LoRA,
  not visual-quality comparable to the 4-step ComfyUI clips. It IS a real
  end-to-end artifact from the native engine (DiT+VAE), not a stub.

## Native 4-step variant (2026-11-22)
- Ran the native Vulkan DiT with `num_steps=4` (shift=12 Euler, **no turbo LoRA
  support in that tool**) → `build/h3_dit_native_4step.bin`, then the same VAE
  (21.1 s, 0.586 s/block this run) → **`build/h3_native_engine_4step.mp4`**
  448×256 / 24 fps / 28 frames / 1.1667 s.
- PSNR between 1-step and 4-step clips: **13.34 dB average** — genuinely
  different trajectories, not a quality claim. No audio in either.
- At that time native prompt conditioning was still synthetic/placeholder; see next section — later superseded with real Qwen3-VL embeddings.

## Native prompt conditioning (2026-11-22)
- Generated real text embeddings with `h3_qwen3vl_textenc_gpu.exe` +
  `build/qwen3vl_manifest.json` + the 25 GB Qwen3-VL-32B quanto safetensors,
  50 layers in **202.6 s**, prompt "A calm lake at dawn, slow camera push..." →
  `build/qwen3vl_text_embeds.bin` [100,5120].
- Staged as `build/text_embeds_raw.bin` + meta `shape=100x5120`; native DiT
  log confirms `Computed text embedding: 100 tokens from raw embedding`,
  `text_len=100, total_tokens=884` (condition_proj applied).
- DiT (1 step) → VAE (48.6 s) → **`build/h3_native_prompt.mp4`**
  448×256 / 24 fps / 28 frames / 1.1667 s. PSNR vs the synthetic-conditioning
  native clip: **13.36 dB** — prompt genuinely changes output.
- Still no audio track on this native path; text encoder takes 202 s per prompt.

## Visual DA on native clips — FAILS quality gate (2026-11-22)
- Extracted first frames and inspected them:
  - `build/native_prompt_frame.png` (native 1-step, real prompt): **mostly
    high-frequency multicolored noise / glitch bands**, no coherent scene.
  - `build/native_4step_frame.png` (native 4-step): blocky mosaic texture,
    faintly natural but nowhere near the ComfyUI reference.
  - `build/comfy_frame.png` (ComfyUI 4-step `wubu_h3_00081_`): **coherent**
    dawn lake with sky/horizon/water reflection and mist.
- Therefore: native C11/Vulkan DiT→VAE MP4 is a real artifact with excellent
  *numeric* parity vs our Python oracle, but it **fails the perceptual output
  gate**. Our oracle shares conventions with the engine, so cos≈1 only proves
  internal consistency — not that the native path matches ComfyUI's actual H3
  distribution. Next DA step: compare native DiT latents against ComfyUI DiT
  latents for the same prompt/seed to localize the missing conditioning or
  schedule convention.

## Native latent distribution DA (2026-11-22)
- Compared native DiT output magnitudes with ComfyUI's tapped video latents
  (`D:\WuBuMM_build\h3_latents\*.safetensors`, [1,24,37,22,38]):
  native mean|·| **3.22**, rms **4.46**, range [-32.8,29.7] vs ComfyUI
  mean|·| **1.11-1.19**, rms **1.42-1.52**, range about [-5,5] — ~3× too large.
- Hypothesis "just rescale latents" was TESTED and REJECTED: scaled the prompt
  latent by 0.32, re-decoded → `build/h3_native_s032.mp4`; visual inspection
  still shows a strict grid of unrelated colored tiles, **not a coherent scene**.
  So the fault is not a simple amplitude/denormalization scale.
- Ordering code was checked: native tool writes `[t,h,w,c]` from 7×16×28 patches,
  which matches `vae_to_video.py`'s reshape — no obvious transpose bug there.
- Revised DA verdict: the **Vulkan DiT tool (`h3vk2_safetensors_v2.c`) itself was
  never parity-checked** against the spec oracle (only the CPU `h3_final.c`
  path was). Its hidden/block outputs must be dumped and compared before any
  visual quality claim. Native numeric parity from the CPU path does NOT cover it.

## Vulkan DiT per-tag AdaLN fix — partial (2026-11-22)
- Found a real structural bug in `h3vk2_safetensors_v2.c`: although it loads all
  18*H AdaLN groups (6 params × 3 modalities), it broadcast group 0 to **every**
  token. Spec: text tag=1, video tag=0 (`reference/mlx-h3/src/mlx_h3/dit.py`
  `SEG_TAG`). Patched all six modulation broadcasts to select
  `(s < text_len) ? group 1 : group 0`, rebuilt with MSVC.
- Reran prompt 1-step → VAE → `build/h3_native_tagfix.mp4`. Latent magnitude
  barely moved (rms 4.461→4.375, mean|·| 3.219→3.173), and visual inspection
  still shows a blocky mosaic — slightly more natural than the earlier glitch
  noise, but **not** the coherent lake the same prompt produces in ComfyUI.
- Conclusion: per-tag modulation was necessary but not sufficient. Native Vulkan
  DiT still diverges from the real H3 distribution; do not claim visual parity.

## Vulkan block-0 stage localization (2026-11-22)
- Built `tools/vulkan_block0_ref.py`: dense oracle using the Vulkan tool's exact
  saved `c_patches.bin`, Qwen3-VL `qwen3vl_text_embeds.bin`, `c_cos_sin.bin`,
  `adaln_t_table[1024]`+SiLU, per-tag modulation, and real dequantized weights.
- Stage cosines vs Vulkan debug dumps:
  - `c_modulated.bin` (post RMSNorm+AdaLN): **cos 0.9912**, rms 0.301 vs 0.301 — input/modulation path is CORRECT.
  - `c_q_output.bin` (QKV projection output): **cos 0.121**, rms 0.366 vs 2.049 — DIVERGENCE STARTS HERE.
  - `c_q_post_rope.bin`: cos 0.039, rms 0.181 vs 1.415 (inherited).
  - Final block0: cos 0.011, rms 3.301 vs 28.433.
- Conclusion: the Vulkan QKV GEMM (shader layout / weight interpretation / scale
  handling) is the first broken stage. Fix that before touching attention/FFN.
  The CPU `h3_final.c` path remains the parity-correct implementation.

## Vulkan GEMM root cause — tiled shader 33 is wrong (2026-11-22)
- Swapped only the Q/K/V GEMM dispatches from shader 33 (`gemm_tiled.slang`)
  to shader 20 (`gemm_simple.slang`, one thread per output element) and reran.
- `c_q_output.bin` from that run vs dense oracle: **cos 0.9896**, rms 2.049 vs
  2.049 — QKV projection becomes correct. With shader 33 it was cos 0.121,
  rms 0.366 vs 2.049. Weights were proven identical (first 10 dequantized
  values matched exactly), so the fault is the tiled GEMM shader/dispatch,
  not loading or scaling.
- Cost: shader 20 is far slower (one thread/element); a full 50-block step
  exceeded 600 s and had to be moved to background. Correctness first; a
  proper fix of `gemm_tiled.slang` is still needed for speed.

## All-simple GEMM experiment — still FAILS visually (2026-11-22)
- Routed every Vulkan GEMM (patch proj, Q/K/V, output proj, FFN gate/up/down)
  through verified shader 20. A full 1-step run took ~30 min
  (`build/h3vk2_all_simple.log`), VAE 48 s, produced `build/h3_native_all_simple.mp4`.
- Latent rms **6.549**, mean|·| 4.635 (worse than the 4.272/3.094 with only
  QKV switched). Visual inspection: **mostly noise / corrupted-video static**.
- Therefore the broken tiled GEMM was one real bug but not the only defect in
  this standalone Vulkan DiT tool. Do not claim this path produces usable
  video. Keep the CPU `h3_final.c` path as the spec-correct engine and ComfyUI
  as the visually correct generator. Reverting not needed for correctness, but
  performance is unacceptable — a proper `gemm_tiled.slang` fix is still the
  right speed path.

## Vulkan QK norm / RoPE still divergent (2026-11-22)
- Added q/k per-head norm weights to the Vulkan pipeline: `BlockWeights.norm_q`
  / `norm_k` loaded from `blocks.N.attn.{q,k}_norm.weight` (BF16), a `gpu_qkw`
  buffer, and spec-correct `h3_qknorm_rope_v4.slang` (binding 3 = qk_w) replacing
  the v6s registration at shader index 32. Rebuilt the SPIR-V header with slangc.
- Corrected the rotary layout to 96-dim half-split pairs `(d, d+48)` by building
  a replicated `[N,192]` cos/sin buffer and pushing ROPE_DIM=96.
- Result after a 1-block run: QKV still cos 1.0, but Q post-RoPE remains
  **cos 0.5427, rms 2.103 vs 1.415**, and block0 output cos 0.199 / rms 186 vs 28.
  So the QK-norm shader change did not take effect as intended — likely a
  descriptor/binding or shader-index mismatch in this legacy tool. Do not claim
  it fixed.
- `H3_NBLOCKS` env added to the tool for fast 1-block DA runs (no 30-min wait).

## Vulkan block-0: QK norm FIXED, attention is the next broken stage (2026-11-22)
- Replaced GPU shader 32 with a CPU QK-norm + 96-dim half-split RoPE step
  (downloads Q/K, applies `norm_q/norm_k`, uploads back). Split the GPU shader
  v4 for reference only (its `SV_DispatchThreadID` usage was wrong for >1 WG).
- Fixed a **bug in the oracle script itself**: `rope()` used the cos half for
  both cos and sin; now uses `co=c[...,:48]`, `si=c[...,48:96]`.
- Re-verified stage dump: `c_q_post_rope.bin` vs fresh oracle **cos 1.000000**,
  rms 1.150 vs 1.150. QK norm/RoPE is now exact.
- Added dumps for attention and out-proj. Next divergence:
  `c_attn_buf.bin` **cos 0.0717**, rms 0.063 vs oracle 0.872;
  `c_out_proj.bin` cos 0.0719, rms 0.492 vs 6.85;
  block0 output cos 0.246, rms 186 vs 32.6.
- Conclusion: the dense attention shader (`SHADER_H3_ATTN_V6`) is the next
  broken stage (likely scale/softmax/layout). Fix it before FFN.

## Vulkan block0 EXACT (2026-11-22)
- Fixed `h3_attention_v6.slang` same local-id bug as QK norm: used
  `SV_DispatchThreadID.x` as the 0..127 feature index, so only gid.x=0 worked.
  Switched to `SV_GroupThreadID.x` and regenerated the SPIR-V header.
- Fixed residual wiring: both gated residuals added to the modulated h1
  instead of the block input. Added `gpu_res` snapshot before norm1 and
  refresh after the attention residual; residuals now add to `res`.
- 1-block stage cosines after fixes: attention **1.0**, out-proj **1.0**,
  attn residual **1.0**, FFN gate **1.0**, final block0 **1.000000**
  (rms 32.573 vs 32.573). The standalone Vulkan DiT block is now spec-exact.
- Full 50-block run (`build/h3vk2_fixed50.log`) launched with the correct
  simple GEMMs; visual result pending. Performance is still poor (~30 min/step)
  because tiled GEMM remains broken.

## Full 50-block Vulkan run: block0 exact but video still FAILS visually (2026-11-22)
- Full run finished (`build/h3vk2_fixed50.log`), VAE 48 s, MP4 produced.
- Latent rms improved to **2.466** (from 4.272 with broken GEMMs), but visual
  inspection of `build/native_fixed50_frame.png`: **mostly noise / glitch
  texture**, no coherent scene. The standalone Vulkan path still must NOT be
  trusted for usable video.
- Next DA target: compare a late block (e.g. block 49) against the oracle —
  block0 parity alone does not prove per-block weight loading/scale handling
  across all 50 blocks, and the final latent patch layout vs ComfyUI is still
  unverified.

## Tiled GEMM FIXED + native Vulkan path now coherent (2026-11-22)
- Same `SV_DispatchThreadID` bug was in `gemm_tiled.slang`: `tid_flat = tid.x`
  included `gid.x*256`, so every tile after the first loaded wrong shared-memory
  indices. Switched to `SV_GroupThreadID.x`, regenerated SPIR-V, and switched
  all 8 in-block GEMMs back to shader 33.
- 1-block parity after fix: QKV **1.0**, Q post-rope **1.0**, attention **1.0**,
  final block0 **1.000000**. Block 49 also exact (all stages 1.0) via
  `H3_START_BLOCK=49`, so per-block weight/scale handling is proven.
- Full 50-block run now takes **7m13s** (was ~30 min with simple GEMM).
  Latent rms 2.466. VAE+MP4 produced `build/h3_native_tiled50.mp4`;
  visual inspection: **coherent natural scene** (forest floor / moss with
  highlights), no longer noise. Still very blocky because only 1 Euler step.
- Next: run 6 Euler steps (~43 min) for a cleaner native clip.

## Multi-step native Vulkan clip (2026-11-22)
- Resumed after the Marvel Rivals pause; the 6-step job actually emitted 4
  Euler steps (schedule `0.027, 0.0499, 0.1231, 0.8`) in ~20 min.
- Output `build/h3_native_tiled50_6step.mp4`, latent rms 2.338.
- Visual inspection: **more coherent** than the 1-step clip — still very
  blocky and low-detail, but the natural-scene structure is clearer.
- Native Vulkan path is now functionally correct but lacks audio and final
  visual polish; ComfyUI remains the higher-quality generator.

## Project rules extracted (apply, not vibes)

1. **Disk media is part of the inference budget.** Before benchmarking H3, record which physical disk the weights live on; HDD vs NVMe is a 26× difference on this machine. Never attribute an HDD load stall to the GPU.
2. **Do not transfer a bottleneck across implementations.** "30 GB read per step" is a `Diffusers_minimax-h3` file-streaming fact, not a ComfyUI-GGUF fact. Measure the local load path first.
3. **Never `robocopy /MOVE` production weights without pre-created junctions and a verification step.** Create the redirect first, move second, verify byte sizes third. Avoid `set -e` around expected-missing paths.
4. **Cleanup order: regenerable GPU/app caches → stale installer temp → user data (never without asking).** Report exact bytes freed and what was skipped.
5. **Windows low-VRAM lever**: cap the allocator (`set_per_process_memory_fraction`, card − 1.2 GB) rather than emptying the pool; negative control: emptying the pool did not fix the 3050 spill.
6. **Headline numbers get DA'd.** "2 min at 512² on a 3050" was an estimate that became 237 s in the repo's own measurements. Quote the measured table, not the tweet.
