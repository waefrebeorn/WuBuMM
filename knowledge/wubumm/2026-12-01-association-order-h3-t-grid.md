# H3 packed layout: association order is part of the contract

**Date:** 2026-12-01 · **Repo:** WuBuMM · **Commit:** the one after e51d4a1

## Defect
`src/wubumm_h3_pack_gen.c::gen_video_grid()` computed the temporal position by folding the
origin into the running sum:

```c
double t = cursor;
for (int k = 0; k < f; k++) t += GEN_RESCALE * k_tok_frames[k % 5];
```

The reference (`comfy/ldm/minimax/model.py::_video_t_grid`) does:

```python
float(origin) + torch.cat([zeros(1), spans[:-1].cumsum(0)])
```

i.e. **cumsum first, then add the origin once**. Mathematically identical, numerically not:
the two packers disagreed on every row of some frames — 64/471 rows (t2va-min), 1024/2847
(t2va-tall), 480/2175 (t2va-odd). Values like `15.333333333333334` vs `15.333333333333332`,
`41.666666666666671` vs `41.666666666666664` — 1–4 ulp, but the doctrine is byte-identical,
and the row was going into a float32 RoPE path.

## Fix
Accumulate the spans, then add the cursor once (`t = cursor + acc; acc += span;`). The simple
packer already did this (`wubumm_h3_pack_temporal_grid` → `origin + acc`), so the two agree
byte-for-byte again.

## Guard
`tools/ab_h3_pack_simple_vs_gen.py` compares the two **shipping C binaries** (`h3_pack_dump`
vs `h3_pack_gen_dump`) with `%.17g` text equality — no tolerance — on 4 no-ref geometries and
is now stage 6 of `tools/h3_gate.sh`. Earlier cross-checks that compared two *Python
re-implementations* proved nothing (the harness was never saved); compare the binaries.

## Why the golden checks did not catch it
`check_h3_ref_golden.py` compares anchors + aggregates with tolerance, so a 1-ulp drift is
invisible there. Exact-row checks against a *second independent implementation* are the only
thing that sees association-order bugs.

## Also verified this pass
`_ref_t_span` uses Python `sum()` (sequential, not pairwise) — `gen_sum_spans()` matches.
`_audio_grid` is `cursor + arange(t)` (single add) — `gen_audio_grid()` matches.
`_video_t_spans` is `FRAME_RESCALE * FRAME_PER_TOKEN[k % 5]` with `FRAME_RESCALE = 5.0/3.0`.
