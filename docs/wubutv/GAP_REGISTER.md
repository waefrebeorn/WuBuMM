# WUBU TV — gap register (the aggregation, organised)

Written 2026-11-28 22:3x EST. Companion to `LINKS_AND_SAUCE.md` in this directory.
This is the *state* file: for each lane, what is owned and verified, what is missing, and
**the gate** that closes it. Tags: ✅ verified (artefact + path) · 🟡 partial · ❓ unchecked ·
🔴 broken/missing.

Rule for this file: a gap is not closed by a document. It is closed by an artefact named in
the gate, produced on this machine, and quoted here with its path.

---

## A. SLOPCANNON lane — music video from a song

**Owned ✅**
- The slerm study: their 5 stages mapped onto our pipeline (`notes/SLOPCANNON_SLERM_STUDY.md`).
- Staff playbook: intake → direction → firing → assembly (`notes/MUSIC_VIDEO_WORKFLOW.md`).
- The live machine contract, pulled and read: `api.slop.cc/v1/capabilities`, HTTP 200,
  8,542 B, `submissionReady=true`. Numbers in `LINKS_AND_SAUCE.md` §1.
- `big-mac` — C11 sample-accurate DAW at `~/code/big-mac` (render path reuse for offline export).

**Missing**
1. 🔴 **No timed plan for a real track.** The playbook is prose; a 3:00 song has never been
   turned into a N-scene plan with per-scene timestamp ranges. No input track exists yet
   (the line has been waiting on a Suno track + lyrics since 2026-10-19).
   *Gate:* one real Suno track + lyrics → `musicvideo/<slug>/plan.json` with N scenes,
   each `{t0,t1,prompt,refs}` and the sum of ranges == track duration ± 1 frame.
2. 🔴 **No scene-audio slice contract.** Their scene unit is 5–15 s at 24 kHz mono, sliced
   server-side. Ours has no slicer, so a local H3 run cannot receive the exact per-scene WAV
   that makes lip-sync possible.
   *Gate:* `tools/scene_audio.py --track <wav> --plan plan.json --out slices/` emitting
   24 kHz mono WAVs whose durations equal the plan ranges exactly, verified by `soxi`.
3. 🔴 **No spend ledger / idempotency discipline on our side.** They require
   `Idempotency-Key`, an echoed quote, and a total credit ceiling. We have neither a budget
   file nor a ledger for video takes.
   *Gate:* `production-ledger.json` with one row per submitted generation (key, quote,
   status, take path) and a `--ceiling` that refuses before submission.
4. 🟡 **Assembly sync is unproven end-to-end.** `big-mac` exists; no music video has been
   assembled from H3 takes through it.
   *Gate:* a 30 s master whose measured A/V offset is 0 samples (ffprobe + waveform
   cross-correlation, quoted as a number).

---

## B. Brainrot lane — the volume format

**Owned ✅**
- Format spec with retention numbers: `docs/brainrot/BRAINROT_FORMAT_2026.md` (three layers,
  1080×1920 @ 30 fps, 0–3/3–15/15–25/25–38 beat windows, 38 s cliff).
- Timeline emitter: `tools/brainrot_timeline.py` (emits the single object that captions,
  voice and SFX all read).
- Asset canon: **24 PNG + 24 WAV pairs on disk**, verified this session at
  `D:/engines/ComfyUI/models/brainrot_refs/italian_brainrot` (24 `.png`, 24 `.wav`).
- Caption recipe (PlayResX/Y, `fontsize = min(200, 1800/n_chars)`, outline 14, karaoke
  `\k`, `\pos(540,1250)`) and the ffmpeg bed-duck + loudnorm commands, both in
  `docs/slerm/SLERM_LIST.md` §6.
- Kokoro parity: ✅ **cos 1.000000000, max|d| 1.037e-05** over 61,800 samples
  (`kokoro-82m-c11-verified-2026-11`).

**Missing**
1. 🟡 **Kokoro voices now load in C11 (verified 2026-11-28); G2P still missing.**
   - ✅ **Style-table reader, byte-exact:** `src/wubumm_kokoro_voice.{c,h}` +
     `tools/kokoro_voice_dump.py` + gate `tools/compare/c_kokoro_voice_st.c`.
     `models/kokoro/voices/{af_heart,am_michael}.pt` → raw F32 `[510,256]` (522,240 B,
     `af_heart` bin sha256 `d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b`).
     Gate output: `bytes_equal=YES max_abs=0`, `ptr_delta=1024 B (expect 1024)`,
     bounds 0 / −3 / 510 / 560 → NULL, 1 / 509 → row, **GATE PASS on both voices**.
   - 🔴 **Still missing: text → phoneme ids.** The verified path consumes
     reference-computed phonemes. There is no G2P in the repo and none installed in
     `.venv_wubumm` (`misaki`, `phonemizer`, `espeakng_loader`, `num2words` all
     `ModuleNotFoundError`). Kokoro's vocab is **IPA** (`models/kokoro/vocab.json`,
     178 tokens), so the honest C11 route is a vendored lexicon + ARPAbet→IPA map +
     number expansion — not a Python dependency.
   *Gate:* `--text "..."` in the C11 CLI emits phoneme ids **and** a `pred_dur` word-timing
   sidecar. Acceptance: a 20-word sentence whose caption events start within ±1 frame of the
   reference PyTorch alignment.
2. 🔴 **No published brainrot test video.** No 1080×1920 MP4 exists anywhere in the repo
   (the only brainrot artefact is `build/acquire_brainrot.log`).
   *Gate:* one 22–45 s 1080×1920 @ 30 fps video, muted gameplay bed 1.25×, captions burned
   from the timeline, loudness −14 LUFS / −1.5 TP measured and quoted.
3. 🟡 **No reference-latent / LoRA lock** per character (ArcFace-scored) so a character
   looks identical across videos. `BRAINROT_ASSET_INDEX.md` item 3, never started.
   *Gate:* same character in two separate generations, ArcFace cos ≥ 0.6 and eyeballed.
4. ❓ **Gameplay bed asset** — no licensed muted loop is recorded in the register.

---

## C. Fruit soap opera lane — the serial

**Owned ✅**
- Our form, written down as rules + refusals: `notes/SERIAL_FORM.md` (7 rules, 3 refusals).
- Ship state with per-unit verdicts: `serials/SERIAL-001_SHIP_STATE.md` — **3 accepted**
  (S-001-0 card, S-001-2 sticker, S-001-4 witness, MD5s recorded), 2 rejected, 4 unfired.
- The lane's external data + craft, aggregated: `LINKS_AND_SAUCE.md` §3.
- Current slate carries the lane as **SHE TOOK MY FACE** (`new-era/NEW_SLATE_PACKET_2026-11-25.md`),
  6 units × 10 s, 16:9, with 15 banked transplants.

**Missing**
1. 🔴 **SERIAL-001 units 1, 3, 5, 6, 7, 8 are unfired/rejected** — the arc is 3/9 shipped and
   the serial is HELD by decree. *Gate:* 9 consecutive ledger rows sharing the serial id, in
   order, one callback max per unit (the R2 gate).
2. 🔴 **SHE TOOK MY FACE has no E1.** Blockers were ruled (bible written 2026-11-27); the
   plain story is owed and unstarted. *Gate:* `new-era/SHE_TOOK_MY_FACE_E1_PLAIN_STORY_DRAFT.md`
   passing the §3 legibility standard, then a 6×10 s cut.
3. 🟡 **Cast continuity lock**: no ref-latent/LoRA per fruit character; the 6-tile ref-frame
   discipline is manual. *Gate:* same as B3, per character.
4. ❓ **Market note, not a gate:** 42 % of the format's volume is Spanish-language and 7 %
   English (Slice, 568 videos). If this lane is meant to travel, the language decision is
   upstream of the writing, not after it.

---

## D. "Number on head" lane — Forehead Numbers / one-rule worlds

**Owned ✅ (as a device, not as a show)**
- The device is banked: `NEW_SLATE_PACKET_2026-11-25.md` DEVICE INDEX **#1 WORN NUMBER**
  ("a value/status written on a body, readable in any frame"), canonical `Part A FACE #4`
  (forehead price), with ~12 variants across FACE / BIG JAR / PETALS / LANDLORD.

**Missing**
1. 🔴 **No show owns the lane.** No bible, no cast, no printed rule, no episode.
   *Gate:* one show bible in `new-era/shows/` whose frame-1 picture is the number, whose
   printed law is the ledger, and whose 5-beat series template is written (introduce →
   react → misinterpret → reveal → new question). 15–40 s vertical.
2. 🔴 **No twist bank.** The format lives or dies on the number turning out to be lying.
   *Gate:* ≥ 10 twists written as one-line premises, each naming what the number *appeared*
   to count vs what it *actually* counted.
3. 🟡 **Vertical pipeline unproven** — same blocker as B2 (no 1080×1920 artefact yet).

---

## E. Cross-cutting engine gaps (these block every lane)

From `docs/STATUS.md` (verified 2026-11-26) — unchanged and still the critical path:

1. 🔴 **No HTTP inference server at all.** Zero sockets/HTTP in `src/`, `tools/`, driver.
   Every run is a fresh process that loads 38 GB. The network cannot be fed by a process
   that only runs on my command line.
   *Gate:* one endpoint that answers a health probe without loading the model, plus one
   generation request that returns a real clip; model stays resident across two requests.
2. ❓ **The 26.7 GB 32B text encoder runs on CPU** (`tools/encode_text_wan2gp.py` does
   `model.to("cpu")`) and is **unmeasured**. Probably dominant per-request cost.
   *Gate:* measured seconds and RSS for one prompt → embeddings.
3. ❓ **VAE decode + MP4 encode unmeasured.** `tools/h3_finalize.py` and
   `tools/audio_vae_decode.py` exist; no timing row in the ledger.
   *Gate:* the two numbers added as ledger rows, on the same box, with `H3_NO_DEBUG=1`.
4. 🔴 **`big-mac` sync path unverified from this profile** — the sample-accurate claim is the
   reason to own the DAW, so it must be measured, not asserted.
   *Gate:* a click track aligned to a known frame offset, measured error 0 samples.
5. 🟡 **Disk headroom:** C: 91 % used (44 GB free of 465 GB), D: 63 % (704 GB free). Model
   staging is disk-bound already (3.03 GB/s vs 5.97 GB/s raw read).

---

## F. Next six actions, in order (each closes one named gate)

| # | Action | Closes | Why it is first |
|---|---|---|---|
| 1 | Kokoro `--text` CLI: G2P + `voice/*.pt` loader + `pred_dur` sidecar | B1 | unblocks *every* lane that needs narration; parity is already proven |
| 2 | One 22–45 s brainrot MP4 (muted bed + Kokoro + burned captions) | B2, D3 | first end-to-end publishable artefact on this box |
| 3 | `tools/scene_audio.py` 24 kHz mono slicer | A2 | prerequisite for lip-sync and for H3's real scene contract |
| 4 | Forehead-Numbers bible + 10 twists | D1, D2 | cheapest new show in the slate; device already banked |
| 5 | Measure text encoder / VAE decode / MP4 encode | E2, E3 | the three unmeasured costs in the serving objective |
| 6 | HTTP server with resident model (health + 1 generation) | E1 | the objective that makes the network *serve* rather than *run* |

Order matters: 1 and 2 produce a shippable artefact with what we already own; 5 and 6 are
the long pole and should not start before their numbers exist.
