#!/usr/bin/env python3
"""Check the general (ref2va / fl2va) C builder against ComfyUI's golden layouts.

Builds a spec from each fixture entry, runs build/h3_pack_gen_dump.exe, and compares seq_len,
segments, pos_first/last/sum and the denoise-mask counts.

Keyframe anchors aren't stored as such in the fixture, but every cond segment's first row is
recorded in `seg_first_pos`, so each keyframe's pixel index is recovered from the anchor equation
`cond_t = text_len + SPAN(refs) + FRAME_RESCALE * frame_index` and required to land on an integer.
That pins every anchor, including the second one in fl2va-both: the earlier version of this check
read only `seg_first_pos[1]`, hard-zeroed the second anchor and reported the entry as PARTIAL,
which made a fully-recorded case look unverifiable.
"""
from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "reference" / "mlx-serve" / "src" / "fixtures" / "minimax_h3_layout.json"
DUMP = ROOT / "build" / "h3_pack_gen_dump.exe"
RESCALE = 5.0 / 3.0
SEG_KIND = {"text": 0, "cond": 1, "cond_audio": 2, "ref_img": 3, "ref_audio": 4, "audio": 5, "video": 6}
SEG_NAMES = {v: k for k, v in SEG_KIND.items()}
TOL = 1e-9


def spans(n: int) -> float:
    return sum(RESCALE * (1, 4, 4, 4, 4)[k % 5] for k in range(n))


def ref_span(r: dict) -> float:
    if r["kind"] == "image":
        return 1.0
    if r["kind"] == "audio":
        return float(r["ref_audio_t"])
    return max(float(r["ref_audio_t"]), spans(r["latent_t"]))


def spec_for(e: dict, kf_frames: list[float]) -> str:
    lines = [f"text {e['text_len']}", f"target {e['latent_t']} {e['latent_h']} {e['latent_w']}",
             "patch 1 2 2", f"audio {e['audio_t']}"]
    for fi in kf_frames:
        # a keyframe of the fl2va family carries one latent frame and no audio in these fixtures
        lines.append(f"keyframe {fi:.17g} 1 0")
    for r in e.get("refs", []):
        if r["kind"] == "image":
            lines.append(f"ref image {r['latent_h']} {r['latent_w']}")
        elif r["kind"] == "audio":
            lines.append(f"ref audio {r['ref_audio_t']}")
        else:
            lines.append(f"ref video {r['latent_t']} {r['latent_h']} {r['latent_w']} "
                         f"{r.get('ref_audio_t', 0)}")
    return "\n".join(lines) + "\n"


def run(spec: str) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.write(spec)
        path = fh.name
    out = subprocess.run([str(DUMP), path], capture_output=True, text=True)
    Path(path).unlink(missing_ok=True)
    if out.returncode != 0:
        raise RuntimeError(f"dumper rc={out.returncode}: {out.stderr.strip()[:300]}")
    rows, segs, meta = [], [], None
    masks = {}
    for line in out.stdout.splitlines():
        if line.startswith("META "):
            meta = [int(x) for x in line.split()[1:]]
        elif line.startswith("POS "):
            p = line.split()[1:]
            rows.append((float(p[0]), float(p[1]), float(p[2])))
        elif line.startswith(("IMG", "AUD")):
            name, *rest = line.split()
            masks[name] = [tuple(int(v) for v in item.split(":")) for item in rest]
        elif line.startswith("SEG "):
            _, kind, start, stop = line.split()
            segs.append([int(start), int(stop), kind])
    return {"rows": rows, "segs": segs, "meta": meta, "masks": masks}


def close(a: float, b: float) -> bool:
    return a == b or abs(a - b) <= TOL * max(abs(a), abs(b), 1.0)


def main() -> int:
    if not DUMP.exists():
        print(f"missing {DUMP.relative_to(ROOT)} — run tools/h3_gate.sh first")
        return 2
    fx = json.loads(FIX.read_text(encoding="utf-8"))
    entries = list(fx.get("ref_layout", [])) + [e for e in fx.get("packed_layout", []) if "cond" in
                                                {s[2] for s in e["segments"]}]
    failed = checked = partial = 0

    for e in entries:
        cond_idx = [i for i, s in enumerate(e["segments"]) if s[2] == "cond"]
        kf_frames: list[float] = []
        if cond_idx:
            origin = float(e["text_len"]) + sum(ref_span(r) for r in e.get("refs", []))
            for ci in cond_idx:
                # every cond segment's own first row pins its keyframe anchor: the fixture records
                # seg_first_pos per segment, not just the first one.
                first_t = e["seg_first_pos"][ci][0]
                fi = (first_t - origin) / RESCALE
                if abs(fi - round(fi)) > 1e-9:
                    print(f"FAIL  {e['name']:20s} cond#{ci} anchor {first_t} is not on an integer "
                          f"pixel frame ({fi})")
                    failed += 1
                    break
                kf_frames.append(float(round(fi)))
            else:
                pass
            if len(kf_frames) != len(cond_idx):
                continue

        try:
            got = run(spec_for(e, kf_frames))
        except RuntimeError as exc:
            print(f"FAIL  {e['name']:20s} {exc}")
            failed += 1
            continue

        rows, segs = got["rows"], got["segs"]
        errs = []
        if len(rows) != e["seq_len"]:
            errs.append(f"seq {len(rows)} != {e['seq_len']}")
        if segs != e["segments"]:
            errs.append(f"segments {segs} != {e['segments']}")

        # every segment's own first row, in segment order. pos_sum alone is order-invariant: it
        # accepted swapped keyframe anchors (55,0) as readily as the correct (0,55).
        pairs: list[tuple[float, float]] = []
        for ci, seg in enumerate(e["segments"]):
            start = seg[0]
            if start >= len(rows) or ci >= len(e["seg_first_pos"]):
                errs.append(f"segment#{ci} has no first row to compare")
                break
            for got_v, want_v in zip(rows[start], e["seg_first_pos"][ci]):
                pairs.append((got_v, want_v))
                if not close(got_v, want_v):
                    errs.append(f"segment#{ci} first row {rows[start]} != {tuple(e['seg_first_pos'][ci])}")
                    break

        n_row_pairs = len(pairs)
        # whole-sequence aggregates: first/last row and the column sums
        col_sum = [sum(r[i] for r in rows) for i in range(3)] if rows else [0, 0, 0]
        for got_v, want_v in zip([rows[0][i] for i in range(3)], e["pos_first"]):
            pairs.append((got_v, want_v))
        for got_v, want_v in zip([rows[-1][i] for i in range(3)], e["pos_last"]):
            pairs.append((got_v, want_v))
        for got_v, want_v in zip(col_sum, e["pos_sum"]):
            pairs.append((got_v, want_v))
        if not all(close(g, w) for g, w in zip([rows[0][i] for i in range(3)], e["pos_first"])):
            errs.append("pos_first differs")
        if not all(close(g, w) for g, w in zip([rows[-1][i] for i in range(3)], e["pos_last"])):
            errs.append("pos_last differs")
        if not all(close(g, w) for g, w in zip(col_sum, e["pos_sum"])):
            errs.append("pos_sum differs")

        # Report the worst deviation in ulp so slow drift is never invisible, and separately the
        # float32 collapse: the position grid is fed to a float32 cos/sin path, so "identical after
        # the cast the model performs" is the parity claim that matters most here.
        def worst_ulp(vals: list[tuple[float, float]]) -> float:
            return max((abs(g - w) / math.ulp(w) if w else (0.0 if g == w else float("inf"))
                        for g, w in vals), default=0.0)

        def worst_rel(vals: list[tuple[float, float]]) -> float:
            return max((abs(g - w) / max(abs(w), 1.0) for g, w in vals), default=0.0)

        f32 = lambda v: struct.pack("<f", v)
        agg_pairs = pairs[n_row_pairs:]
        row_pairs = pairs[:n_row_pairs]
        f32_same = all(f32(g) == f32(w) for g, w in row_pairs)

        if e.get("img_update_true") is not None:
            n = sum(1 for _, u in got["masks"].get("IMG", []) if u)
            if n != e["img_update_true"]:
                errs.append(f"img_update_true {n} != {e['img_update_true']}")
        if e.get("audio_update_true") is not None:
            n = sum(1 for _, u in got["masks"].get("AUD", []) if u)
            if n != e["audio_update_true"]:
                errs.append(f"audio_update_true {n} != {e['audio_update_true']}")

        checked += 1
        if errs:
            failed += 1
            print(f"FAIL  {e['name']:20s} " + "; ".join(errs[:3]))
        else:
            print(f"PASS  {e['name']:20s} seq={len(rows)} segments+anchors+aggregates match golden "
                  f"(rows {worst_ulp(row_pairs):.0f} ulp / f32 "
                  f"{'identical' if f32_same else 'DIFFERS'}; aggregates {worst_rel(agg_pairs):.1e} rel)")

    print(f"\nREF LAYOUT: {'PASS' if failed == 0 else 'FAIL'} ({checked} checked, {partial} partial, "
          f"{failed} failed of {len(entries)})")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
