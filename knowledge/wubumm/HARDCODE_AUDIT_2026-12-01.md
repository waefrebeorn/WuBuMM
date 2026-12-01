# Capacity-hardcode audit, 2026-12-01

Run with `skills/hardcode-elimination/scripts/audit_capacity_limits.py --root . --show 400`. **1291 hits.** That number is
a grep count, not a defect count — this file records what the classes actually are, so the next session does not start by
"fixing" tensor shapes.

## Class breakdown and triage

| class | hits | verdict |
|---|---|---|
| prompt: fixed array | 318 | mostly spec — `char path[1024]` + `snprintf(path, sizeof path, ...)` is already bounded and correct; token-id and buffer arrays in bench tools sized for the bench's own fixed shape |
| prompt: MAX_* macro | 72 | mostly spec — `#define FD 14336` next to the tensor it describes is documentation, not a decision about what the program accepts |
| media: resolution literal | 5 | **false positive** — `{ 896, 7168, 5376 }` is the qkv projection shape in a shape table, not a resolution |
| media: W/H macro | 4 | `MAX_FRAMES 2600` guarded at `tools/music3_generate.c:109` *and* the refusal prints both numbers (skill-compliant) |
| prompt: len guard | 7 | **false positive** — `if (seq_len > 0)` / `if (text_len > 0 && text_embeddings)` are entry guards, not ceilings |
| prompt: truncation | 3 | one real defect (below), two legitimate bounded writes |
| model: layer count | 2 | false positive — `int n_blocks = 0;` is an initialiser |
| capacity: magic size literal | 5 | bench-only allocations (`malloc(sizeof(float)*4096)` in `bench_native.c`), not on the model path |

## The one real defect class, and why it is not being fixed

`src/wubumm_qwen3vl_textenc.c` (built by `build_compile.bat`, still listed in `build_engine.bat`'s CANON list) has the
textbook pair:

- `cur = &m->tensors[m->n_tensors++];` — unchecked index against `MAX_TENSORS 2000`
- `if (len > 255) len = 255;` — silent identifier truncation

Both are latent **today**, and barely: `build/qwen3vl_manifest_compact.json` holds **1601 tensors** (399 short of the cap)
with a longest name of **66** bytes. The next model size up, or a 4B manifest that also lists the vision tower, crosses
2000 and `m->tensors[m->n_tensors++]` writes past the array into the model struct itself. The live engine parser
(`h3vk2_safetensors_v2.c`) has no fixed tensor table at all — this ceiling exists only in the dead tool.

**It is not fixed because nothing reads what it writes.** `main()` writes `build/qwen3vl_text_embeds.f32`; the live
pipeline reads `build/qwen3vl_text_embeds_v5.f32`, produced by `qwen3vl_encoder.py` (a real tokenizer) and consumed by
`apply_conditioning.py` from `run_full_pipeline.sh`. The C11 tool also tokenises byte-by-byte into a 128-slot array, so
its output is not a drop-in for the Python path. This is exactly the pitfall the skill warns about: a byte-level
pseudo-tokenizer with a 128-token clamp that looks like the cause of bad renders while the engine reads a different file.

The real finding is not the clamp — it is that **the text encoder is the one stage of the pipeline that is not C11.**
`build_engine.bat` advertises a canonical native encoder whose output nobody consumes, while the shipped path requires a
Python venv (`/d/code/Wan2GP/.venv_win`) and a tokenizer. Porting that properly (tokenizer + embeddings + final norm,
gated on cos 1.0 against `_v5.f32`) is a real task, and it is the honest gap against "C11 porting is a reason, not an
excuse" — not the 255-byte clamp in a file on no path.

## Left per class (for the next pass)

- Live model path: no capacity defect found in the sampled classes; `if (text_len > total_tokens) text_len =
  total_tokens;` at `h3vk2_safetensors_v2.c:459,493` is a bounded-write guard with correct semantics, and making it loud
  would print once per layer, so it stays silent by choice.
- Dead path `src/wubumm_qwen3vl_textenc.c`: 2 latent defects (unchecked tensor cap, name truncation) + a 128-token clamp
  and a modulo-wrap on token ids (`tok[i] % QWEN_VOCAB_SIZE` yields a negative index for a negative id). Decide the
  file's fate — port it properly or retire it — rather than hardening code on no path.
- Not yet triaged: the remaining ~870 spec hits (tensor dims) and the 318 fixed-array hits in `tools/`.
