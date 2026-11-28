# Model inventory & organization — 2027 cleanup

Generated 2026-11-28 from a live filesystem scan
(`tools/disk_audit.py` + inventory pass). **57 files ≥200 MB, 391 GiB total.**

## Canonical locations (one home per model)

| role | path | notes |
|---|---|---|
| WuBuMM H3 active weights | `C:/AI_NVMe/models/h3/` | mmap'd; SSD; referenced by `wubu_http_server.c`, `gate.sh`, `gate_text_fast.sh` |
| WuBuMM text encoder | `C:/AI_NVMe/pi3/models/text_encoders/` | 14.61 GiB nvfp4-awq; hardlinked into `models/` (one inode) |
| pi3 ComfyUI install | `C:/AI_NVMe/pi3/models/diffusion_models/` | live; `fl2va_pruned_int8`, `pi2step_merged_int8` |
| Wan2GP model zoo | `D:/code/Wan2GP/ckpts/` | fp16 base, int8 convrot, turbo merges, VAEs, TAE |
| WuBuRVC | `D:/models/rvc/` | **created today** — was empty; see below |
| ComfyUI bench | `D:/engines/ComfyUI/models/` | the slerm bench target |
| Experimental H3 variants | `D:/models/h3/breakingdarules/` | mtvedit / video-edit experiments |

## Why the SSD keeps the hot set

WuBuMM `mmap`s GGUF and safetensors (`PROT_READ, MAP_PRIVATE`), so disk is in the
**hot path**, not just startup. Measured: SSD ~2.2 GB/s cached vs HDD **110 MB/s** (20×).
RAM is 63.9 GB. Hot set = `pi2step_f16` 37.5 + `pi2step_i8` 19.5 + encoder 14.6 = **71 GB**,
which *exceeds* RAM — so moving it to the HDD would thrash the page cache on every run.
Hot weights stay on `C:`. Cold/archival weights may live on `D:`.

## WuBuRVC — was missing entirely, now populated and verified

`wuBuRVC` (`~/code/wuburvc`, C11) needs **HuBERT** (content features) and **RMVPE** (f0).
A full-disk search found **none**. Now in `D:/models/rvc/`:

| file | size | verification |
|---|---:|---|
| `rmvpe.pt` | 172.8 MB | **loads** — 741 tensors, 90.47 M params, `torch.float16`, first `unet.encoder.bn.weight` |
| `hubert_hf/pytorch_model.bin` | 360.1 MB | **loads with `weights_only=True`** — 211 tensors, 94.4 M params, no fairseq needed |
| `hubert_base.pt` | 180.7 MB | fairseq *pickled object* — needs a placeholder-module shim; kept as reference only |
| `pretrained_v2/f0G40k.pth`, `f0D40k.pth` | 69.7 / 136.3 MB | RVC generator/discriminator seeds |

**Design decision:** the C11 engine loads the **HF `pytorch_model.bin`**, not the fairseq
pickle. Unpickling a fairseq model object into a C pipeline is exactly the third-party
dependency the creed forbids; `weights_only=True` proves the HF file is a plain tensor dict.
`tools/rvc_weight_probe.py` reports tensor count/params/dtype for any `.pt` and is how the
rmvpe/fairseq files were checked.

RMVPE is **fp16** — the C11 loader must either keep fp16 or convert on load; do not assume f32.

## Reclaimed this session (verified byte-identical before each delete)

| GiB | what | why |
|---:|---|---|
| 19.61 | `Wan2GP/models/minimax_h3/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot` | orphan copy; `ckpts/` version kept |
| 21.19 | 2× `fl2va_pruned_fp8_Q4_0.gguf` staging copies (incl. `nvme_` alias) | `ComfyUI/models/unet` kept |
| 39.07 | `D:/models/h3/pi3_diffusion_models/{pi2step_merged,fl2va_pruned}_int8` | live `C:/AI_NVMe/pi3` kept |
| 14.61 | `ComfyUI/output/c1test/native_gpu_00001_.safetensors` | ComfyUI *output* artifact, not a model |
| 9.14 | 16 stale `.incomplete` HF fragments | abandoned partial downloads |
| 12.05 | C: caches (Temp, NVIDIA DXCache/GLCache, Edge/Chrome, CrashDumps) | regenerates |

**C: 36.81 → 48.79 GB free. D: 634 → 788.54 GB free.**

## Two traps that produced false positives — do not repeat

1. **Hardlinks.** `pi3/acquire_all.sh` uses `ln -f`, so `models/qwen3vl…` and
   `pi3/models/text_encoders/qwen3vl…` are **one inode** (`links=2`). Deleting one frees **zero**.
   Always `stat -c %h` first.
2. **Prefix hashes lie.** `pi2step_f16_mtvedit.safetensors` matched `pi2step_f16` on
   size *and* a 16 MB prefix, but **differs mid-file** — it is a genuine mtvedit variant.
   Two `sfm_model` zips matched on a 32 MB prefix and differ on full sha256.
   Only delete on full identity or ≥3-offset agreement, and check size.

## Retirement candidates — none safe to retire on current evidence

I initially ranked four files as retirable. Checking further killed all four:

- **`MiniMax-H3-FL2VA-fp16.safetensors` (37.54 GiB)** — Wan2GP's `defaults/minimax_h3_*.json`
  reference models by **HuggingFace URL**, not local filename. Filename grep therefore cannot
  see usage at all, and this is the non-pruned base for `minimax_h3_fl2va.json`. **In use.**
- **`minimax_h3_pi2step_f16_mtvedit` (37.48 GiB)**, **`minimax_h3_mt_video_vae_int8_convrot`
  (2.62 GiB)** — 2 days old; genuine mtvedit variants (mid-file differences prove they are not
  copies of the base models). **Recent work, in use.**
- **`MiniMax-H3-Turbo-v4-600EMA-MERGED` (19.61 GiB)** — 82 days old, no filename refs, but same
  URL-keyed blind spot. **Unproven either way.**

So the honest total: **0 GiB of safe retirements.** All reclaimed space came from
byte-identical duplicates, output artifacts, abandoned downloads and caches — not from
retiring models. If you want the Turbo merge or `pi4step` (37.47 GiB, 4 days old, no refs in
WuBuMM/Wan2GP/pi3) gone, that is a judgement call, not something a grep can prove.

## Rules going forward

- One canonical copy per model; store the path in this table when a model is added.
- Never junction the hot H3 set — the RAM/disk budget above says it will thrash.
- Anything not referenced by a runnable config/graph is a *candidate*, never an automatic delete.
- Re-run `tools/disk_audit.py <out.json> D:/ C:/AI_NVMe/` and this inventory after any big download.
