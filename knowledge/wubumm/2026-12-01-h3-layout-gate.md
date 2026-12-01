# H3 layout gate — what it checks and why it now means something (2026-12-01)

## Result

```
$ bash tools/h3_gate.sh
== build h3_pack_dump          OK
== layout fixture              PASS (source-parsed)
== pack AB vs reference        AB H3 PACK: PASS  8/8 cases
H3 GATE: PASS
```

Separately, the tokenizer gate finished with `TOKENIZER GATE: PASS`, `GATE_EXIT=0` — encoder AB,
apostrophe matrix (4123), 3000-string fuzz, decode/stream/wrapper stages all green.

## The fixture checker was a no-op — fixed

`tools/check_h3_layout_fixture.py` opened with a claim of checking the C source against the golden
dump, and carried a `define()` helper that parsed `#define NAME value` out of the source. It was
never called. Every assertion was `c["X"] == <literal>`, where `c` came from the same JSON being
"validated" — so the script compared the fixture to itself and passed regardless of the engine.

Now it parses the executing sources:

| constant | parsed from | method |
|---|---|---|
| `frame_per_token` | `h3vk2_safetensors_v2.c` | regex on the array initialiser |
| `frame_rescale` | same | `5.0 / 3.0` expression, evaluated |
| spatial scale | same | multiplier on the `hpos[i] = ...` line |
| frame table + rescale + spatial | `src/wubumm_h3_pack.c` | same, on the packer's own constants |
| shift formula | `src/h3vk2_sched.c` | regex on the `sigmas[i] = ...` expression |
| sigma curve | computed | 8 fixture rows, worst delta 3e-6 |

Falsified before trusting it: setting `PACK_ROPE_SPATIAL_SCALE` to 16.0 makes the checker print
`FAIL packer spatial scale` and exit 1; the file was restored with `git checkout` and re-verified.

Two honest limits recorded by the script itself: `sigma_shift`, `sigma_shift_audio` and
`AUDIO_LATENT_FPS` are **not named constants** in the C — shift is a runtime argument to
`h3vk2_sched_create` and the audio clock is documentation plus a runtime row count. The script
therefore checks the shift *formula* and the curve it generates, and reports fps as `INFO` rather
than pretending to have verified a macro that doesn't exist.

## The packer

`src/wubumm_h3_pack.c` builds `[text | keyframe conditions | target audio | target video]` with
float64 (t,h,w) rotary positions, per-row modality tags and the three index vectors. Verified
bit-exact against `MiniMaxH3PrepareLayoutStep.build_packed_sequence` across 8 geometries, including:

- `fl2va` with `("first","last")` anchors (the pairwise-summation anchor),
- per-row text tags with 0-valued keyframe vision rows,
- rectangular latents (32x48) and a 3-channel soundtrack,
- 129 latent frames, which pushes NumPy's `pairwise_sum` into its recursive split regime.

`tools/ab_h3_pack.py` compares `position_ids` for exact float64 equality and tags/indices exactly.
`tools/h3_gate.sh` bundles build + fixture + AB so a layout change cannot land unverified.

## Still open

- `src/wubumm_h3_engine.c:386-389` still fabricates tags (`first seq → 0`, rest `1`) and uses
  `pos = i`. It is a text→video demo without audio rows, so it cannot consume the packer's full
  layout; the correct fix is for the engine to run the packed layout including audio, not to bolt
  the packer underneath a layout that lacks those rows.
- `h3vk2_safetensors_v2.c` implements the **t2va** layout faithfully (text → audio rows → video,
  matching spatial/temporal formulas, sequential cumsum, channel-major audio with width extremes)
  but has no keyframe condition rows and no per-row text tags — `fl2va` / `ref2va` are unported.
