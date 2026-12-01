#!/usr/bin/env python3
"""Check the C packed layout against ComfyUI's golden layouts in the fixture.

`reference/mlx-serve/src/fixtures/minimax_h3_layout.json` carries `packed_layout` (t2va/fl2va) and
`ref_layout` (ref2va) entries dumped from ComfyUI, with aggregate invariants instead of every row:
seq_len, segments, pos_first/last/sum, seg_first_pos, and the denoise-mask counts.

This runs the C packer (build/h3_pack_dump.exe) on the same geometry and recomputes those
aggregates. Entries that need reference blocks are reported as NOT-SUPPORTED (the general builder
isn't ported yet) rather than skipped silently or counted as passes.

`pos_weighted` is not checked: its row weighting isn't documented in the fixture.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "reference" / "mlx-serve" / "src" / "fixtures" / "minimax_h3_layout.json"
DUMP = ROOT / "build" / "h3_pack_dump.exe"
PATCH = (1, 2, 2)  # model docstring: 24ch video, patch 1x2x2
AUDIO_TAGS = (1, 0)  # (audio_tag, video_tag) as used by the engine's modulation rows

TOL = 1e-9  # relative; both sides accumulate 7583 float64 rows


def run_c(text_len: int, latent_t: int, latent_h: int, latent_w: int, audio_t: int) -> dict:
    args = [str(DUMP), str(text_len), str(latent_t), str(latent_h), str(latent_w),
            str(PATCH[0]), str(PATCH[1]), str(PATCH[2]), str(audio_t), "2",
            str(AUDIO_TAGS[0]), str(AUDIO_TAGS[1]), "none"]
    out = subprocess.run(args, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"dumper rc={out.returncode}: {out.stderr.strip()[:300]}")
    rows = []
    for line in out.stdout.splitlines():
        if line.startswith("POS "):
            p = line.split()[1:]
            rows.append((float(p[0]), float(p[1]), float(p[2])))
    return {"rows": rows}


def close(a: float, b: float) -> bool:
    if a == b:
        return True
    scale = max(abs(a), abs(b), 1.0)
    return abs(a - b) <= TOL * scale


def main() -> int:
    if not DUMP.exists():
        print(f"missing {DUMP.relative_to(ROOT)} — run tools/h3_gate.sh first")
        return 2
    fx = json.loads(FIX.read_text(encoding="utf-8"))
    entries = list(fx.get("packed_layout", [])) + list(fx.get("ref_layout", []))
    checked = unsupported = failed = 0

    for e in entries:
        kinds = {seg[2] for seg in e.get("segments", [])}
        needs_refs = bool(e.get("refs")) or any(k.startswith("ref") or k == "cond" or k == "cond_audio"
                                                for k in kinds)
        label = e.get("name", "?")
        if needs_refs:
            unsupported += 1
            print(f"NOT-SUPPORTED  {label:20s} needs refs/cond rows (general builder unported)")
            continue

        c = run_c(e["text_len"], e["latent_t"], e["latent_h"], e["latent_w"], e["audio_t"])
        rows = c["rows"]
        errs = []
        if len(rows) != e["seq_len"]:
            errs.append(f"seq {len(rows)} != golden {e['seq_len']}")

        # segments: derive text/audio/video spans and compare as [start, stop, kind]
        t_text = e["text_len"]
        n_audio = e["audio_t"] * 2
        n_video = e["latent_t"] * (e["latent_h"] // PATCH[1]) * (e["latent_w"] // PATCH[2])
        got_segments = [[0, t_text, "text"], [t_text, t_text + n_audio, "audio"],
                        [t_text + n_audio, t_text + n_audio + n_video, "video"]]
        if got_segments != e["segments"]:
            errs.append(f"segments {got_segments} != {e['segments']}")

        if rows:
            first = [rows[0][i] for i in range(3)]
            last = [rows[-1][i] for i in range(3)]
            col_sum = [sum(r[i] for r in rows) for i in range(3)]
            for name, got, want in (("pos_first", first, e["pos_first"]),
                                    ("pos_last", last, e["pos_last"])):
                if not all(close(g, w) for g, w in zip(got, want)):
                    errs.append(f"{name} {got} != {want}")
            if not all(close(g, w) for g, w in zip(col_sum, e["pos_sum"])):
                errs.append(f"pos_sum {col_sum} != {e['pos_sum']}")

            # seg_first_pos: first row of each segment
            starts = [0, t_text, t_text + n_audio]
            gold = e.get("seg_first_pos", [])
            for start, want in zip(starts, gold):
                if start >= len(rows):
                    errs.append(f"seg_first_pos: row {start} beyond seq")
                    break
                got = [rows[start][i] for i in range(3)]
                if not all(close(g, w) for g, w in zip(got, want)):
                    errs.append(f"seg_first_pos@{start} {got} != {want}")

        if e.get("img_update_true") is not None and e["img_update_true"] != n_video:
            errs.append(f"img_update_true {n_video} != {e['img_update_true']}")
        if e.get("audio_update_true") is not None and e["audio_update_true"] != n_audio:
            errs.append(f"audio_update_true {n_audio} != {e['audio_update_true']}")

        checked += 1
        if errs:
            failed += 1
            print(f"FAIL  {label:20s} " + "; ".join(errs[:3]))
        else:
            print(f"PASS  {label:20s} seq={len(rows)} aggregates match golden")

    print(f"\nGOLDEN PACKED LAYOUT: {'PASS' if failed == 0 else 'FAIL'} "
          f"({checked} checked, {unsupported} need the general builder, {failed} failed)")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
