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
