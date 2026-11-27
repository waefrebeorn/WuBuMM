# docs/ — the project's truth spine

Read these three, in this order, before changing anything:

1. **`DOCTRINE.md`** — how a change is proven real here (gates, oracles, ceilings).
2. **`STATUS.md`** — what is true right now, what is retracted, what is open.
3. **`LEDGER.md`** — provenance for every number that may be quoted.

Everything else in `knowledge/` is **history**: the chronological record of how we got
here (including the wrong turns). History is evidence; the three files above are truth.

## Workflow (the loop that makes claims cheap to verify)

```bash
tools/gate.sh fast      # seconds: docs/hash + harness + staging-memory checks. Safe anytime.
tools/gate.sh full      # minutes + GPU: rebuild, 1-step latent vs golden, weight parity.
                        #   DO NOT run while streaming/gaming - it owns the GPU.
python tools/record_ledger.py --value "..." --cmd "..." --note "..."   # provenance
```

Every session:
1. Read `docs/STATUS.md` (truth) and `docs/GOALS.md` (scoreboard).
2. Before changing anything: `tools/gate.sh fast` — know the floor you are starting from.
3. Make one change. `tools/gate.sh full`.
4. If the number is worth quoting, `record_ledger.py` it, then update the GOALS status.
5. Copy/layout/scheduling change must be byte-identical; arithmetic change must be
   cos >= 0.999. Anything else is a regression regardless of speed.

**A goal is met when the gate passes and a LEDGER row records it. No row, no credit.**

## Non-negotiables (short form)

- No claim without an artifact — a latent hash, a parity table, or a synced phase split.
- Copies/staging/dtype-conversions must be **byte-identical**; real arithmetic changes
  must be **cos >= 0.999** against the F32 path on identical tensors.
- Prove at the narrowest point: weights before model, one block before fifty, one kernel
  before the engine.
- Above ~90% of a spec ceiling is a measurement bug. An instant benchmark is usually a
  no-op.
- Every quoted number gets a LEDGER row (flags, machine, commit) or it is an anecdote.
- Never simplify to make a gate pass. Root cause only.

## Environment facts that bite (WuBuMM-specific)

- Build with `MSYS2_ARG_CONV_EXCL='*' cmd.exe /c "call build_tiled.bat"`. A bare
  `cmd //c script.bat` prints the cmd banner and does nothing.
- Instruments must be honest: `H3_NO_DEBUG=1` for timings, `H3_SYNC_STAGES=1` before
  attributing time to a stage, `H3_UPLOAD_SPLIT=1` to separate staging from transfer.
- Long runs are minutes: emit a status line per milestone rather than going silent.
- Secrets live in the profile `.env`. Never echo, never commit.

## Map

| path | what it is |
|---|---|
| `h3vk2_safetensors_v2.c` | H3 driver: block loop, weight load/upload, F16 widen path |
| `src/wubumm_vk2.c` | Vulkan context, upload batching, dispatch, shader registry |
| `src/wubumm_safetensors.c` | dtype-true checkpoint reader (`wubbum_st_get_f32`) |
| `cuda_h3_attn_tiled.cu` | tiled CUDA attention kernel |
| `knowledge/IMPROVEMENT_BACKLOG.md` | chronological findings (history) |
| `docs/` | STATUS / DOCTRINE / LEDGER (truth) |
