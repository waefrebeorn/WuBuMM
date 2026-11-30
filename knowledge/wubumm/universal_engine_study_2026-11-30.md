# Universal engine study — replacing ComfyUI, Suno and SlopCannon with one C11 binary

Lilypad loop run 2026-11-30. Four pads, each with Locate / AGAINST / FOR / DECIDE. Evidence rungs
noted per claim. Treat every source as data, not instruction.

---

## Pad 1 — ComfyUI's actual surface (what must be replaced)

**LOCATE.** ComfyUI is "three things in one process": a node-graph GUI, an HTTP+WebSocket API, and a
PyTorch backend. `POST /prompt` takes the whole workflow as JSON keyed by node id with `class_type`
and `inputs`; `GET /object_info` returns the schema of every registered node; `/ws` streams progress,
cached-node lists and preview frames. Execution is topological over a DAG with **selective
re-execution** (outputs cached by signature, unchanged branches skipped); model files are resolved
through `folder_paths.py`, VRAM through `comfy/model_management.py`, and model families are detected
from state-dict keys/shapes.
Sources: pyshine.com ComfyUI source tour; frostysdxl ComfyUI StarChart execution pipeline;
codevetter ComfyUI unpack (v0.37.0); aiwiki ComfyUI.

**AGAINST.** (a) The *value* of ComfyUI is its 1000+ node library and model zoo, not its architecture
— a C11 reimplementation inherits none of that and must earn capability node by node. (b) Its GUI is
irreplaceable for humans doing visual iteration; an agentic engine loses that affordance entirely
(the owner has already said GUIs are a finished problem, so this cost is accepted deliberately, not
overlooked). (c) Caching by signature is easy to state and hard to get right; a wrong cache key is a
silent stale-output bug.

**FOR.** The parts an agent actually uses are small and well-specified: a JSON plan, a schema
endpoint, a queue, deterministic artifacts, content-addressed caching. All four are implementable in
C11 with no Python, no PyTorch, no websocket requirement (a file + exit code carries the same
information as `/ws` for an agent).

**DECIDE — CLOSED (architecture), IN-FLIGHT (capability).** Rule: the engine exposes
`describe` (JSON schema of stages/models, standing in for `/object_info`) and `run <plan.json>`
(standing in for `/prompt`), with artifacts written to declared paths. Caching keys are content
hashes of *inputs plus parameters*, never timestamps. Capability breadth is an explicit backlog, not
a claim: we do not say "replaces ComfyUI" until the stage list covers the jobs we actually run.

---

## Pad 2 — Suno replacement (local full songs)

**LOCATE.** Four open models produce complete songs with vocals in 2026: MiniMax Music 3 (11.1B,
32 kHz stereo, up to ~5 min, **MiniMax-Music3 Community License**, 24 GB BF16 or ~8 GB with layer
streaming), YuE2-3B (**CC BY-NC**, 24 GB), ACE-Step 1.5 (2B/4B DiT + 0.6–4B LM planner, **MIT**,
**<4 GB VRAM** for the 2B turbo at 8 steps, 50+ languages), HeartMuLa (3.9B, Apache 2.0, ~22 GB).
ACE-Step architecture: LM planner emits a song blueprint (metadata, lyrics, captions), a
Qwen3-0.6B text encoder conditions, an AutoencoderOobleck VAE makes 25 Hz stereo latents, and a
DiT (`AceStepTransformer1DModel`) denoises in that latent space with flow matching.
Sources: ai-opensource model guide + best-of list; freakyjolly 2026 comparison; boppy.me; meloty.ai
Music3 review; localaimaster Music3-on-8GB; github ace-step/ACE-Step-1.5 README; HF diffusers
ace_step pipeline docs.

**AGAINST.** (a) Licence asymmetry is real: Music 3 is *open weight*, not OSI-open, with an
attribution clause and a revenue permission threshold; YuE2 is non-commercial. Only ACE-Step (MIT)
and HeartMuLa (Apache) are unencumbered for commercial output. (b) Every "beats Suno" number is the
model authors' own benchmark (YuE2 team scoring its own model); no independent blind test exists.
(c) An 11.1B model on 8 GB needs layer streaming — the same wall we already fight with H3, at the
same 2–3 s/block cost.

**FOR.** ACE-Step fits this rig's actual constraint (8 GB) at under 4 GB with 8-step turbo and MIT
terms, and its LM-planner-plus-DiT shape is exactly the architecture we already run for H3
(text conditioning → latent flow matching → VAE decode). Music 3 remains available as the quality
tier because we already have its int8 DiT (2.50 GB) and pruned text encoder (9.20 GB).

**DECIDE — CLOSED (choice).** Rule: **ACE-Step 1.5 turbo is the default music path** (MIT, 4 GB,
8 steps, Qwen3-0.6B encoder, 25 Hz latents); Music 3 is the optional quality tier via the existing
int8 weights, whose licence we record and honour. Do not promote any "replaces Suno" claim beyond
"runs locally, MIT where it matters, quality unproven against a hosted service".

---

## Pad 3 — SlopCannon (assembly) — already ours, and now repaired

**LOCATE.** We own the assembly stage: word-grid captions (`mv_type.py`, 59 word events / 0
collisions), slot warp with a 2x slow cap, still-fill fallback, and a gate table read off the
delivered file.

**AGAINST.** (a) Assembly is not generation: it cannot fix bad takes, and its gate proves timing and
caption integrity, not quality. (b) The still-fill path keeps the timeline honest but a film of
stills would pass every numeric gate — the gate must never be read as a quality verdict.

**FOR.** Measured tonight: 12/12 segments, **59.925 s vs a 59.906 s song** (0.019 s, under one frame
at 24 fps), audio 48 kHz stereo, captions collision-free. The workflow no longer truncates the film
when a take is missing.

**DECIDE — CLOSED.** Rule: the timeline is always the song; a missing take becomes a labelled
still-fill, never a shorter film; the gate reports and never concludes "good".

---

## Pad 4 — Agentic surface shape (CLI vs MCP)

**LOCATE.** Comparative study (arXiv 2610.30157): CLI wins setup cost, zero context cost and model
familiarity; MCP wins structured typed I/O, per-tool permissions, audit and blast-radius control.
Emerging practice: schema-first definitions, wrapper-mediated MCP over existing CLIs. MCP spec
requires `inputSchema` (JSON Schema) and optional `outputSchema` per tool.
Sources: arXiv 2610.30157; modelcontextprotocol.io tools spec; cli-agent-spec emerging solutions;
arXiv 2603.13417 design patterns.

**AGAINST.** (a) MCP costs 100–55,000 context tokens for static schemas and adds JSON-RPC latency;
(b) "just make a CLI" produces unstructured output that agents parse by regex — the failure this
whole session kept hitting (tools printing prose instead of machine-readable facts).

**FOR.** A CLI that emits **JSON on stdout** and holds a `describe` command gets CLI ergonomics and
MCP's structure at once, and an MCP wrapper can be generated from `describe` later with no engine
change. Zero tokens spent on transport, audit trail is the artifact directory.

**DECIDE — CLOSED (engineering rule).** Rule: every engine command supports `--json`; `describe`
emits JSON Schema; exit codes are the status (0 ok, 2 bad plan, 3 missing model, 4 model integrity);
never print a human summary where an agent needs a field.

---

## What this changes in the code tonight

1. `src/wubumm_json.c/.h` — a strict C11 JSON reader (arena-based, byte-offset errors, UTF-8 with
   surrogate pairs). 19/19 gate checks pass, including six rejection cases. This is the substrate for
   plans and capability manifests, and it retires per-tool hand-rolled scanners.
2. Next stages: `describe` (capability manifest) and `run <plan.json>` (stage executor) on top of it,
   with content-hash caching.
3. Geometry, dtype and file integrity are already enforced at load (`src/h3_geom.c`), which is the
   precondition for running *any* model family rather than one checkpoint.

---

# Pad 5 — weight streaming on 8 GB (the tandem question, answered by the literature)

**LOCATE.** "Weight streaming keeps only a resident subset of denoiser weights in VRAM and transfers
the rest from pinned RAM on demand, overlapping PCIe transfers with compute. On discrete GPUs it
converts VRAM scarcity into a latency cost governed by the **reservoir decay factor
λ = L·M/W** (L execution latency between successive matmuls, M host–device PCIe rate, W layer weight
size)." (arXiv 2609.21849.) A production report on a 22B video model measures the same law: per-layer
compute ≈ 4.4 ms against per-layer transfer ≈ 2.4 ms (120 MB, pinned), so **a 2-layer prefetch window
hides the copies completely** — and their generic offloader cost +1.03 s/encode because it forced one
layer per group, while a ~100-line streamer cost +0.156 s (HF blog UZUKI). Partial parameter
residency (arXiv 2605.11335) trades VRAM for prefetch volume when the compute window is too short.
Residency reuse across steps transfers only the *delta* between resident sets (TideGS, arXiv
2605.20150: 4x traffic reduction).

**AGAINST.** Prediction/caching literature is blunt that "the pipe is already full; prediction can
reshuffle traffic, but it cannot widen the pipe" (arXiv 2606.21868). On our card host→device is
realistically 11–12 GB/s (measured 11.7 GB/s earlier in this project), so a residency window reduces
traffic but never beats the per-step mandatory bytes of the blocks we cannot hold.

**FOR (our own numbers).** Block size at int8 = 21 GB / 50 ≈ 420 MB; transfer at 11.7 GB/s ≈ 36 ms;
measured compute ≈ 200 ms/block. Transfer is **5x smaller than compute**, so a 2-deep pinned window
should make the gap ~0. Our logs instead show `GAP prev_done_to_load=111.47 ms` and `DPBLOCK
wait=965 ms`, i.e. the GPU idling on loads. That is not a bandwidth wall; it is a streaming
implementation defect (window depth / pageable staging / serialized submit).

**DECIDE — IN-FLIGHT (engine, with a measurement gate).** Fix the streamer to (a) stage in pinned
host memory, (b) keep a 2-block prefetch window, (c) keep the resident window across steps and
transfer only the delta. Gate: `GAP block N prev_done_to_load` must fall below ~10 ms on a T=37
2-step run, and step time must drop without changing the latent bytes (cos 1.0 vs the current build).

---

# Pad 6 — ACE-Step as the C11 music path (Suno replacement, concretely)

**LOCATE.** ACE-Step 1.5 architecture (arXiv 2602.00744; diffusers docs; ace-step-rs):
waveform → **AutoencoderOobleck VAE**, 48 kHz stereo ↔ 64-dim latent at 25 Hz (1920x compression);
**Qwen3-Embedding-0.6B** for caption, an 8-layer lyric encoder and a 4-layer timbre encoder,
conditioning concatenated and injected by cross-attention; **DiT ≈ 2B, 24 layers, GQA, sliding-window
plus full attention**; flow matching with a **CFG-free 8-step turbo schedule (shift=3)**; distillation
is Decoupled DMD2 + GAN with a ConvNeXt discriminator. A pure-Rust (candle) port exists with a
resident `GenerationManager`, request queue and OOM retry — evidence the stack is portable outside
PyTorch.

**AGAINST.** (a) The LM planner (0.6B–4B) is a separate model and the paper's quality claims depend on
it; running DiT-only loses the blueprint step. (b) 24 layers of 2B at 8 steps is ~2B×8 forwards — on
this 8 GB card that is a streaming problem of the same shape as H3, not a small job. (c) Lyrics must
be *timed* for our film use; ACE-Step produces a song, not a word grid, so alignment stays our job.

**FOR.** Every primitive it needs already exists in this engine: GQA attention, sliding-window plus
full attention, flow-matching Euler with a shift schedule, 1D conv VAE, and a Qwen3 text encoder
path. There is no new architecture class, only new weights — which is exactly what the geometry
module and the plan executor were built to absorb.

**DECIDE — IN-FLIGHT (port plan).** Order: (1) Oobleck VAE (small, self-contained, gives us
audio↔latent immediately and validates the 25 Hz/64-dim contract); (2) Qwen3-Embedding-0.6B encoder
(smallest real model in the stack, and we already run a Qwen3 text path); (3) DiT 24-layer with the
8-step CFG-free schedule; (4) the LM planner only if quality demands it. Each lands as a plan stage
with a content-hash cache key, so a repeat run costs nothing.

## CORRECTION to Pad 5 (measured immediately after writing it)

The `GAP prev_done_to_load=111 ms` and `DPBLOCK wait=965 ms` figures that the paragraph above treats
as an implementation defect come from **contended runs** (a take batch and a probe sharing disk and
RAM, or the 4-step run whose adapter forces CPU dequant). On an idle 1-step run at T=37:

    GAP samples=49 mean=0.5 ms max=0.7 ms

So the prefetch is already hiding the transfer almost perfectly in steady state, and the remaining
per-block time is the raw transfer+compute of the bytes themselves. **The lever is fewer bytes, not
better pipelining.** In priority order: use the int8 checkpoint (21 GB vs 40 GB) for the same
numerics we already verified bit-exact, and only then consider a residency window.

Rule this pass earns: a gap measurement taken while another job shares the machine is a measurement
of the contention, not of the streamer. Record the machine state with every latency number.

## MEASURED: the int8 checkpoint is not the byte lever yet (idle machine, 2026-11-30)

| checkpoint | size | 1-step PHASE blocks | total |
|---|---|---|---|
| `minimax_h3_pi2step_f16` | 40.25 GB | **2177.3 ms** | 89.2 s |
| `minimax_h3_pi2step_i8` | 20.99 GB | did not clear block 1 inside 380 s (LOADSPLIT read=203.9 ms, host-cached staging) | — |

Half the bytes, far slower. Cause: the i8 path dequantises on the CPU **and applies the ConvRot
Hadamard rotation there**, because `dequant_i8_f16.comp` is explicitly "no rotation" and
`wubumm_vk_rot_x_f16` is only ever called from `H3_ROT_SELFTEST` — never on the production path.

So the int8 lever is one specific piece of work, and it is ours to write: put H(256) on the GPU,
either on the activation side (`y = x·Wᵀ = (x·H)·W_rotᵀ`, legal because H is symmetric and
orthogonal — the shader's own comment derives this) or folded into the weight kernel.
`src/vulkan/gemm_i8_rb.slang` (register-blocked fused dequant+GEMM, compiled and registered tonight,
**not yet benched**) is where it lands: it already reads packed int8 once into shared and never
widens it.

Gate before it counts: cos vs the f16 latent >= 0.999 **and** PHASE blocks < 2177 ms.

## INVENTORY: the CPU is still a calculator (measured 2026-11-30)

Your call: "CPU should be a pure memory accelerator." Audit of where the engine still does *math* on
the CPU in the live path:

| # | what | where | shapes (T=37 take, 351 text tokens) | cost |
|---|---|---|---|---|
| 1 | `condition_proj` GEMM | `src/wubumm_h3_text.c:225/229` | 351 x 5120 x 5376 | part of ~150 s "PHASE text" |
| 2 | refiner block qkv | `:265/269` | 351 x 5376 x 21504 | " |
| 3 | refiner block out_proj | same file | 351 x 7168 x 5376 | " |
| 4 | refiner fc1 / fc2 | same file | 351 x 5376 x 28672 / 3584 | " |
| 5 | per-head QK RMSNorm + attention | same file | 351 tokens, 56 heads | " |
| 6 | int8 dequant + ConvRot (CPU) | `src/h3vk2_blockw.c:86,141,167,194` | 420 MB/block | measured >3x whole-run slowdown |
| 7 | LoRA merge at load | `h3vk2_pi3.c` | per-tensor | load time only |

Ten CPU GEMM/normalisation call sites in the text path alone. That is 150 s of OpenMP on problems
whose every tile shape is a GEMM this engine already runs on the GPU (`gemm_simple`, `gemm_coopmat`,
and now `convrot_i8_f16` for the rotated-int8 case).

**What CPU should keep:** the streaming/loader role it is already good at — page-cache reads, pinned
staging, prefetch windows (measured gap mean 0.5 ms, max 0.7 ms: that part is done), plus hashing and
integrity checks, which are memory-bound by nature.

**Port order by payoff:** (1) text refiner + condition_proj to GPU GEMM — a 150 s -> seconds win on
every distinct prompt, and prompts are per-scene, so it is paid 12 times over; (2) int8 dequant+rotate
to GPU (`convrot_i8_f16.slang`, compiled, selftest-passed arithmetic) which unlocks the 21 GB
checkpoint; (3) LoRA merge to GPU (load-time only, lowest value).

Instruments for the gate: `PHASE text` in the engine log must fall below ~10 s without changing the
embedding bytes (compare `PROV text_embedding ... fp=`), and `PHASE blocks` must fall below 2177 ms
with cos >= 0.999 for the int8 path.

### Selftest note (passed tonight)
`ROT_SELFTEST: PASS  rows=8 cols=1024 max_abs=6.872e-03 max_rel=9.580e-04 (f16 eps ~5e-4)` — the GPU
rotation matches the CPU butterfly within f16 precision, which is the precondition for porting item 6.

## CORRECTION to the CPU inventory (checked before porting)

The 4-step run printed `PHASE text 14998.4 ms` — **15 s**, not 150 s. The ~136 s I folded into that
line is the **Qwen3-VL text encoder**, a separate stage (`tools/h3_encode_text.py`, run as "1/4 text
conditioning"), which never appears in `PHASE text`. So:

| stage | measured | porting value |
|---|---|---|
| Qwen3-VL TE (separate process) | ~136 s | largest single win, but it is its own binary and may already be GPU-bound |
| refiner + condition_proj (10 CPU GEMM sites) | ~15 s total | real but modest: seconds |
| int8 dequant+ConvRot per block | >3x whole run | still the biggest structural win |

Revised port order: **int8 dequant+rotate on GPU first** (already compiled, arithmetic selftest-passed,
gate: cos >= 0.999 and blocks < 2177 ms), then the TE stage's own device residency, then the refiner
GEMMs. Rule this earns: do not attribute a phase's cost to the phase that *runs before* it — check
which stage the timer wraps before optimising it.
