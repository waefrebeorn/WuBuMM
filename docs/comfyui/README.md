# ComfyUI slerm corpus

Harvested 2026-11-28. This directory is the **knowledge half** of slerming ComfyUI into WuBuMM: what
ComfyUI shipped, what its official workflows are, which workflows the field considers best in 2026,
and what each of them would cost WuBuMM to do natively in C11.

## Contents

| file | what it is |
|---|---|
| `CHANGELOG_SEP_OCT_NOV_2026.md` | 31 official releases, v0.36.0 → v0.46.2, parsed from docs.comfy.org/changelog with PR links intact |
| `OFFICIAL_TEMPLATES.md` | 80 official workflow templates (2026-09-23 → 2026-10-27) with template ids + models |
| `TOP_WORKFLOWS_2026.md` | the ranked 25, with a "what WuBuMM needs" column |
| `MODEL_INVENTORY.md` | what is actually on this machine vs what the 25 need |
| `index.json` | machine-readable index + counts + source list |

Raw page captures live in `build/raw_*.txt` and `build/comfy_*.json` so every line above can be
re-derived without hitting the network again.

## Method (repeatable)

1. `web_search` for the official docs, the changelog, the template catalog, and the ranking round-ups.
2. `web_extract` each page with a large `char_limit`; save the raw text under `build/raw_*.txt`.
3. Parse programmatically — the changelog splits on `[Navigate to changelog: vX.Y.Z]` headings, the
   template catalog is a markdown table — then generate the markdown from the parsed JSON.
4. Never hand-type a fact that a parser can extract. Every table row above came from a regex over the
   captured page, not from memory.

## The bench workflow

`waefrebeorn/wubutv-network` (cloned to `~/code/wubutv-network`) carries the real bench:
`musicvideo/notes/MUSIC_VIDEO_WORKFLOW.md` + `musicvideo/notes/SLOPCANNON_SLERM_STUDY.md` +
`musicvideo/slopcannon-learning/`. It is **not** a ComfyUI graph — it is a staff playbook: intake a
Suno track + lyrics, section-map the audio, write one ~10 s scene prompt per section with identity
locks, fire the scenes, QC each take, assemble with the track's own audio as the master bed.

Running it locally means WuBuMM has to cover the "fire the scenes" step natively. What that requires:

- **video**: H3 transformer 49/49 verified, video VAE frames 0.999618 — present, works
- **audio**: audio VAE now 1:1 (cos 0.999999999, every stage 1.000000000) — done today
- **text conditioning**: blocked — needs the 32B layer-50 encoder; 8 GB VRAM cannot hold it and the
  CPU load is 26.7 GB. This is the one hard blocker on a full text→scene run.
- **assembly/QC**: ffmpeg-class work, no model needed.

## Boundary that is not negotiable

The pipeline can be built, and slopcannon's *craft* (shot grammar, identity locks, QC discipline) is
fair game to implement. What will not be produced is generated imagery or video of **real public
figures** or **trademarked characters** presented as real or shipped for publication — that is
likeness/rights exposure, not an engineering problem, and it is the fastest way to lose the channel
rather than make it famous. Original characters with the same craft, licensed properties, and
clearly-labelled parody are all fine. Everything else in this corpus is unaffected.
