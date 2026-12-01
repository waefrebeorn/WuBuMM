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

---

# 2026-12-01 (later): the fl2va-both "PARTIAL" was a hole in the check, and pos_sum was hiding it

`check_h3_ref_golden.py` reported `PARTIAL dev_fl2va_both` with the excuse "2nd keyframe anchor not
recorded in fixture". It **is** recorded: `seg_first_pos` has one entry per segment, and
`seg_first_pos[cond_segment_index][0]` is that keyframe's first row. The check only read index 1,
hard-zeroed every later anchor, and then skipped `pos_first/pos_last/pos_sum` for the entry.

Worse, `pos_sum` alone cannot tell anchor role apart — it is order-invariant. Feeding the builder
`(first=55, second=0)` instead of `(0, 55)` sums identically, so the "passing" entries were never
proving the block order either.

Fixed: anchors are now derived from **every** cond segment's own first row (required to land on an
integer pixel frame), and every segment's first row is compared in segment order. `PASS` lines now
report `rows N ulp / f32 identical|DIFFERS; aggregates X rel` so slow drift is visible instead of
being absorbed by the tolerance.

Current state: 8/8 entries PASS, 0 partial, 7 entries with rows at **0 ulp**, `dev_fl2va_both` at
**1 ulp** on the cond#2 anchor (`603.6666666666666` vs golden `603.6666666666667`) — f32-identical,
so the float32 cos/sin path sees the same angles.

**Open (❓ DA flag):** IEEE `512.0 + (5.0/3.0)*55 = 0x1.2dd5555555555p+9`, and so do `275/3 + 512`
and `5*55/3 + 512`. The golden is one ulp **above** all of them, so the fixture's cond#2 anchor was
produced by some upstream expression we have not identified (the fixture comes from mlx-serve, whose
float64 path we cannot re-run here on the spot). Not a defect we can attribute to the C without
knowing the reference expression; do not "fix" it by biasing — find the producer.
