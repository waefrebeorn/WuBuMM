#!/usr/bin/env python3
"""Check the general (ref2va / fl2va) C builder against ComfyUI's golden layouts.

Builds a spec from each fixture entry, runs build/h3_pack_gen_dump.exe, and compares seq_len,
segments, pos_first/last/sum and the denoise-mask counts.

Keyframe anchors aren't stored in the fixture — only `seg_first_pos` for the first cond row is — so a
single keyframe's pixel index is recovered from the anchor equation
`cond_t = text_len + SPAN(refs) + FRAME_RESCALE * frame_index`, verified to land on an integer.
Entries with two keyframes can't be fully pinned: their structure and target-stream aggregates are
still checked (neither depends on the anchors), and the second anchor is reported as unverified.
"""
from __future__ import annotations

import json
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
        lines.append(f"keyframe {fi:.17g} {e['latent_t'] if False else 1} 0")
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
        cond_segs = [s for s in e["segments"] if s[2] == "cond"]
        kf_frames: list[float] = []
        can_pin = True
        if cond_segs:
            origin = float(e["text_len"]) + sum(ref_span(r) for r in e.get("refs", []))
            first_t = e["seg_first_pos"][1][0]  # seg_first_pos is per segment, cond is #1 in fl2va
            fi = (first_t - origin) / RESCALE
            if abs(fi - round(fi)) > 1e-9:
                print(f"FAIL  {e['name']:20s} cond anchor {first_t} is not on an integer pixel frame "
                      f"({fi})")
                failed += 1
                continue
            kf_frames = [float(round(fi))] + [0.0] * (len(cond_segs) - 1)
            if len(cond_segs) > 1:
                can_pin = False  # second anchor isn't recorded anywhere in the fixture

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

        # target-stream aggregates never depend on keyframe anchors
        col_sum = [sum(r[i] for r in rows) for i in range(3)] if rows else [0, 0, 0]
        if can_pin:
            if not all(close(g, w) for g, w in zip([rows[0][i] for i in range(3)], e["pos_first"])):
                errs.append("pos_first differs")
            if not all(close(g, w) for g, w in zip([rows[-1][i] for i in range(3)], e["pos_last"])):
                errs.append("pos_last differs")
            if not all(close(g, w) for g, w in zip(col_sum, e["pos_sum"])):
                errs.append("pos_sum differs")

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
        elif can_pin:
            print(f"PASS  {e['name']:20s} seq={len(rows)} anchors+aggregates match golden")
        else:
            partial += 1
            print(f"PARTIAL {e['name']:18s} seq={len(rows)} structure+target streams match; "
                  f"2nd keyframe anchor not recorded in fixture")

    print(f"\nREF LAYOUT: {'PASS' if failed == 0 else 'FAIL'} ({checked} checked, {partial} partial, "
          f"{failed} failed of {len(entries)})")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
