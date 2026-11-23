# pi-H3 speed evidence on RTX 2080 SUPER 8GB (2026-11-23)

Rig: ComfyUI 0.45.0, torch 2.9.0+cu128, venv `C:\AI_NVMe\pi3\venv`,
launch flags `--port 8189 --disable-pinned-memory --lowvram`.

| job | resolution / frames | seed | result | wall |
|---|---|---|---|---|
| `pi3_test_2step_00001_` | 864x480 / 124 | 42 | coherent fox, audible audio | 1h01m18s |
| `pi3_warm2_` | same prompt/seed, only prefix changed | 42 | cache hit, instant re-save | ~2s |
| `pi3_small_` | 448x256 / 39 | 43 | coherent fox | 38.34s total, 14.52s/step |
| `pi3_warmfull_` | 864x480 / 124 | 44 | IN FLIGHT | pending |

Conclusions (evidence ladder):
- Cold first run spends ~29m23s in "Model Initializing ..." before step 1.
  This is a one-time shape-specific compile/initialization cost, not a
  per-step cost: the small cached job did 2 steps in 29s.
- Identical prompt replays are fully cache hits; only the SaveVideo node runs.
- Changing seed forces the sampler to rerun but model nodes can stay cached.
- Full-resolution warm timing is NOT yet measured. Do not claim a speedup
  until `pi3_warmfull_` completes and its two step times are read from the log.
- `--disable-pinned-memory` is a suspect for slow dynamic-VRAM weight staging;
  A/B it only after the warm-cache baseline is known.
- Duplicate adapter load (`LoraLoaderModelOnly` + `Load LakonLab Adapter`) is
  present in the reference workflow; removing it is an untested hypothesis,
  not a fix. Test only with a visual gate.

Accepted next actions: finish warmfull measurement; then A/B pinned memory and
duplicate adapter removal at 448x256/39f (fast gate), and only promote a change
to 864x480/124f if the small clip stays coherent.
