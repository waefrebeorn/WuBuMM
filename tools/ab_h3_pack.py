"""1:1 parity: the C packer vs the reference `build_packed_sequence`.

Calls the real diffusers implementation (MiniMaxH3BeforeDenoiseStep.build_packed_sequence) and the C
dumper (tools/h3_pack_dump.c -> build/h3_pack_dump.exe), then compares:
  * position_ids  — bit-exact float64
  * token_tags / video_indices / audio_indices / text_indices / counts — exact

Exit 0 only if every case matches on every row.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep

ROOT = Path(__file__).resolve().parent.parent
build_packed_sequence = MiniMaxH3PrepareLayoutStep.build_packed_sequence
DUMP = ROOT / "build" / "h3_pack_dump.exe"

CASES = [
    # name, text_tags, frames, lh, lw, patch(t,h,w), audio_lat, channels, atag, vtag, anchors
    ("t2va-min", [1] * 7, 7, 16, 16, (1, 2, 2), 8, 2, 1, 0, ()),
    ("fl2va-first", [1] * 7, 7, 16, 16, (1, 2, 2), 8, 2, 1, 0, ("first",)),
    ("fl2va-first-last", [1] * 7, 7, 16, 16, (1, 2, 2), 8, 2, 1, 0, ("first", "last")),
    ("keyframe-vision-rows", [1, 1, 1, 0, 0, 1, 1], 7, 16, 16, (1, 2, 2), 8, 2, 1, 0, ("first", "last")),
    ("22-latents", [1] * 12, 22, 16, 16, (1, 2, 2), 24, 2, 1, 0, ("first",)),
    ("rect-32x48", [1] * 5, 10, 32, 48, (1, 2, 2), 16, 1, 1, 0, ()),
    ("oddup-patch", [1] * 9, 9, 18, 20, (1, 2, 2), 12, 3, 2, 1, ("first",)),
    # 129 spans pushes numpy's pairwise_sum into its recursive regime
    ("pairwise-recursive", [1] * 5, 129, 16, 16, (1, 2, 2), 8, 1, 1, 0, ("first", "last")),
]


def run_c(tags, frames, lh, lw, patch, audio_lat, channels, atag, vtag, anchors) -> dict:
    args = [str(DUMP), str(len(tags)), str(frames), str(lh), str(lw), str(patch[0]), str(patch[1]),
            str(patch[2]), str(audio_lat), str(channels), str(atag), str(vtag),
            ",".join(anchors) if anchors else "none", ",".join(str(t) for t in tags)]
    out = subprocess.run(args, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"dumper failed rc={out.returncode}: {out.stderr.strip()}")
    meta = None
    pos = []
    idx = {}
    for line in out.stdout.splitlines():
        if line.startswith("META "):
            meta = [int(x) for x in line.split()[1:]]
        elif line.startswith("POS "):
            p = line.split()[1:]
            pos.append((float(p[0]), float(p[1]), float(p[2]), int(p[3])))
        elif line.startswith(("VIDEO", "AUDIO", "TEXT")):
            name, *rest = line.split()
            idx[name.lower()] = [int(x) for x in rest]
    return {"meta": meta, "pos": pos, "idx": idx}


def run_ref(tags, frames, lh, lw, patch, audio_lat, channels, atag, vtag, anchors):
    import torch
    t = torch.tensor(tags, dtype=torch.long)
    return build_packed_sequence(
        text_token_tags=t,
        num_latent_frames=frames,
        latent_height=lh,
        latent_width=lw,
        num_audio_latents=audio_lat,
        patch_size=patch,
        audio_channels=channels,
        audio_tag=atag,
        video_tag=vtag,
        keyframe_anchors=tuple(anchors),
    )


def main() -> int:
    if not DUMP.exists():
        print(f"MISSING dumper: {DUMP} (build it first)")
        return 2
    failures = 0
    for name, tags, frames, lh, lw, patch, audio_lat, ch, atag, vtag, anchors in CASES:
        c = run_c(tags, frames, lh, lw, patch, audio_lat, ch, atag, vtag, anchors)
        p_ids, t_tags, v_idx, a_idx, x_idx, n_cond, n_cond_audio = run_ref(
            tags, frames, lh, lw, patch, audio_lat, ch, atag, vtag, anchors)

        seq = p_ids.shape[0]
        meta = c["meta"]
        errs = []
        if meta[0] != seq:
            errs.append(f"seq {meta[0]} != {seq}")
        if meta[1] != v_idx.numel():
            errs.append(f"n_video {meta[1]} != {v_idx.numel()}")
        if meta[2] != a_idx.numel():
            errs.append(f"n_audio {meta[2]} != {a_idx.numel()}")
        if meta[3] != x_idx.numel():
            errs.append(f"n_text {meta[3]} != {x_idx.numel()}")
        if meta[4] != n_cond:
            errs.append(f"n_cond {meta[4]} != {n_cond}")
        if meta[5] != n_cond_audio:
            errs.append(f"n_cond_audio {meta[5]} != {n_cond_audio}")

        ref_pos = p_ids.tolist()
        for i in range(min(seq, len(c["pos"]))):
            ct, ch_, cw, ctg = c["pos"][i]
            rt, rh, rw = ref_pos[i]
            if (ct, ch_, cw) != (rt, rh, rw):
                errs.append(f"pos[{i}] C=({ct!r},{ch_!r},{cw!r}) REF=({rt!r},{rh!r},{rw!r})")
            if ctg != int(t_tags[i]):
                errs.append(f"tag[{i}] C={ctg} REF={int(t_tags[i])}")
            if len(errs) > 6:
                break

        for key, ref in (("video", v_idx.tolist()), ("audio", a_idx.tolist()), ("text", x_idx.tolist())):
            if c["idx"].get(key) != ref:
                errs.append(f"{key}_indices differ")

        if errs:
            failures += 1
            print(f"{name:24s} FAIL  " + "; ".join(errs[:4]))
        else:
            print(f"{name:24s} OK    seq={seq} rows bit-exact")

    print(f"\nAB H3 PACK: {'PASS' if failures == 0 else 'FAIL'}  {len(CASES) - failures}/{len(CASES)} cases")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
