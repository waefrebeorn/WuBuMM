# pi-H3 speed evidence on RTX 2080 SUPER 8GB (2026-11-23)

Rig: ComfyUI 0.45.0, torch 2.9.0+cu128, venv `C:\AI_NVMe\pi3\venv`,
launch flags `--port 8189 --disable-pinned-memory --lowvram`.

| job | resolution / frames | seed | result | wall |
|---|---|---|---|---|
| `pi3_test_2step_00001_` | 864x480 / 124 | 42 | coherent fox, audible audio | 1h01m18s |
| `pi3_warm2_` | same prompt/seed, only prefix changed | 42 | cache hit, instant re-save | ~2s |
| `pi3_small_` | 448x256 / 39 | 43 | coherent fox | 38.34s total, 14.52s/step |
| `pi3_warmfull_` | 864x480 / 124 | 44 | INTERRUPTED after step 1 | step 1 8m07s, step 2 >22m |
| `pi3_nodup_small_` | 448x256 / 39 | 43 | coherent fox (slightly softer) | 44.16s total, 13.72s/step |
| `pi3_pinned_small_` | 448x256 / 39 | 43 | coherent | 45.65s cold, 22s sampling |
| `pi3_pinned_warm_` | 448x256 / 39 | 44 | coherent fox | 22.63s total, 10.71s/step |
| `pi3_pinned_full_` | 864x480 / 124 | 45 | coherent fox, audio -21.8/-10.4 dBFS | 13m36s total, 403.33s/step |

Conclusions (evidence ladder):
- Cold first run spends ~29m23s in "Model Initializing ..." before step 1.
  This is a one-time shape-specific compile/initialization cost, not a
  per-step cost: the small cached job did 2 steps in 29s.
- Identical prompt replays are fully cache hits; only the SaveVideo node runs.
- Changing seed forces the sampler to rerun but model nodes can stay cached.
- Full-resolution warm timing is INCONCLUSIVE/NEGATIVE: step 1 improved from
  29m23s to 8m07s after Triton cache warmup, but step 2 exceeded 22m and the
  job was interrupted at 30m. Do not claim a full-res speedup.
- Duplicate adapter load A/B is CLOSED: removing `LoraLoaderModelOnly` still
  gives a coherent fox, but it is NOT faster (44.16s vs 38.34s at 448x256/39f).
  Reject this as a speed fix; keep the reference workflow unchanged.
- FULL-RES PINNED RESULT: 13m36s total (2 steps at ~400s/step) for 864x480/124f,
  a coherent fox frame and audible audio (-21.8 mean / -10.4 peak dBFS).
  Versus the original cold 61m18s this is 4.5x faster. It is still far from
  the published 34.6s on an unlocked 3090; do not call it "fast" yet.
- PINNED MEMORY A/B CLOSED: `--disable-pinned-memory` was the bottleneck.
  With pinned memory enabled (removed the flag), warm 448x256/39f run = 22.63s
  total / 10.71s per step vs no-pinned 38.34s / 14.52s. That is 26% faster
  sampling and 41% faster wall clock; the frame is still a coherent fox.
  Use `--lowvram` WITHOUT `--disable-pinned-memory` from now on.

Accepted next actions: finish warmfull measurement; then A/B pinned memory and
duplicate adapter removal at 448x256/39f (fast gate), and only promote a change
to 864x480/124f if the small clip stays coherent.
