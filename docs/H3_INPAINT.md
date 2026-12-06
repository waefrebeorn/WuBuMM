# H3 inpainting — what Linoy Tsaban's 8-step pipeline actually does, and what it costs us

Source studied: <https://x.com/linoy_tsaban/status/2128525918947971268> →
Space `linoyts/video-replace-background` (vendored, read-only, at `research/h3_inpaint/`).
Models it pulls:

| role | repo | note |
|---|---|---|
| foreground extraction | `Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen` | LTX-2.5 22B + IC ("in-context") LoRA producing an alpha matte; **step 1–4**, not H3 |
| inpainting | `diffusers-modular/minimax-h3-inpainting` | same H3 weights, **no weight surgery** — a conditioning mode |
| speed | `lightx2v/Minimax-H3-Turbo-Fusion` | distillation LoRA, the "few-step" half |
| base (pruned) | `multimodalart/MiniMax-H3-Pruned` | smaller trunk for the Space's 8-step budget |

The interesting claim is the second row: **H3 inpainting is not a new model and not a new
architecture — it is a latent/timestep conditioning mode on the same DiT.** The Space's own
`h3_inpaint_blocks.py` says so in its header, and that is the whole reason this is portable to
our C11 engine.

## The mechanism (read from `h3_inpaint_blocks.py`, 46 KB)

1. **The mask is on ROWS, not pixels.** A row of the packed sequence is one token: it carries one
   timestep and is written back as a whole. So a pixel mask must be reduced to one value per
   video row first — see `tools/h3_inpaint_mask.c` below.
2. **Each row rides its own timestep.** For mask value `m ∈ [0,1]`:
   `t_row = 1 − m·(1 − t)`, then clamped to the conditioning timestep: preserved rows sit at
   `pin = max(t, 0.999)`, regenerated rows at exactly `t`. Endpoints are selected exactly, not
   lerped, so `m=0` and `m=1` are bit-exact.
3. **Preserved rows are written back every step**, from the source noised to `0.999`
   (`sigma = 1e-3`, i.e. essentially clean). The scheduler is *overruled* row by row. This is
   the difference between inpainting and "init image": an ordinary re-noise smear destroys the
   preserved content because the DiT sees it at a timestep it was never trained to read.
4. **Audio is masked on its own clock** — 40 latents/s vs 24 fps — and packed channel-major;
   reduction is a max onto the audio latent grid, then repeated per channel.
5. **Quiet failure mode:** masked rows are "relabelled", so anything that only approximates the
   row timestep is off-distribution. There is no graceful degradation here.

## What our engine already has (so the port is small)

| need | state in `h3vk2_safetensors_v2.c` |
|---|---|
| per-token AdaLN modulation | **exists** — `h3_fill_bcast` fills a per-token modulation buffer from an AdaLN row (`:404`) |
| timestep table | **exists** — `adaln_t_table` is `[1025, k]`, indexed by quantised t (`:3207`) |
| per-row write-back hook | **exists** — the first-frame anchor path restores anchor rows at the top of *every* step, before patch projection (`:3165`) |
| row-mask reduction | **missing** → built, `tools/h3_inpaint_mask.c` |
| per-row timestep *vector* | **missing** — today a step has one scalar t per modality tag, not per row |
| mask/source plumbing | **missing** |

## Phase 1 (done, verified): the reduction

`tools/h3_inpaint_mask.c` — C11, no deps, opaque internals, one responsibility.

* spatial: PyTorch `adaptive_max_pool2d` bands, `start = floor(i·in/out)`, `end = ceil((i+1)·in/out)`
* temporal: the `(1,4,4,4,4)` cycle inside 17-frame chunks; a mid-chunk tail belongs to the last latent frame
* patch: `2×2` max — a row is one token, so the strongest of its four latent pixels wins
* quantise: `ceil(m·256)/256` — rounding **up**, so a partly masked row never rounds to preserved

Gate (`--raw WxH --frames N --lh LH --lw LW`):

```
F=  22 px=128x224 lat=8x14  rows=  196  identical=True  maxdiff=0.0
F=  22 px=100x180 lat=6x18  rows=  189  identical=True  maxdiff=0.0
F=  39 px= 64x 96 lat=4x 8  rows=   96  identical=True  maxdiff=0.0
F=   5 px= 33x 47 lat=2x 4  rows=    4  identical=True  maxdiff=0.0
F= 107 px=100x140 lat=6x10  rows=  480  identical=True  maxdiff=0.0
all preserve → 0.0 exactly;  all regenerate → 1.0 exactly
```

Byte-identical (`maxdiff = 0.0`, 100 % of values) against a numpy implementation of the same
spec, on uneven grids where a wrong band formula cannot hide. A 1:1 gate, not a cos-sim gate,
because this is integer/exact work.

## Phase 2 (next): per-row timesteps in the DiT

The change is narrow because modulation is already per-token:

1. build the distinct row timesteps (`≤ levels+1 = 257`) per step, quantise to the `[1025,k]`
   table, fill one modulation row per distinct value;
2. when broadcasting, select the modulation row per video row instead of per tag — a per-row
   `memcpy` of 944 rows costs ~1–2 ms against the existing 2 ms segment-copy path;
3. `m == 1` for every row must reproduce today's scalar path **bit-for-bit** — that is the
   regression gate, and it is checkable on the existing golden latent.

## Phase 3: conditioning plumbing

* `H3_INPAINT_ROWS=path.f32` + `H3_INPAINT_SOURCE=latents.f32`
* source noised to `0.999` once, written back every step at the anchor hook (`:3165`)
* audio rows: same treatment on the 40 Hz clock, channel-major

## Not in scope here

`LTX-2.5-22b-IC-LoRA-Alpha-Gen` is a 22 B second model — foreground extraction stays outside the
engine; we take a finished mask (or alpha matte) as input. `Minimax-H3-Turbo-Fusion` is a LoRA,
and LoRA application is a separate work item; the pi-1.5 2-step checkpoint already covers the
few-step budget at 8 GB.

## Honesty note

Nothing in this document claims an engine capability that is not built. Phase 1 exists and is
verified; phases 2–3 are specified against real code locations, not guessed ones.
