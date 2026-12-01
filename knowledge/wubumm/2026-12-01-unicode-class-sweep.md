# Unicode class parity — exhaustive, by enumeration (2026-12-01)

## Claim
The C11 tokenizer's pre-tokenizer classes (`\p{L}`, `\p{N}`, `\s`, apostrophe rule) agree with
HuggingFace `tokenizers` 0.21.4 on **every** code point, not on a sample.

## Evidence
Tool: `tools/tok_codepoint_sweep.py` (drives the C11 CLI `build/wubumm_tok_encode.exe` against the
same `tokenizer.json` through the Python wrapper, compares id vectors).

Result (verbatim, `build/_codepoints.log`):

```
CODEPOINT SWEEP: 3336192 contexts over U+0000..U+10FFFF, 0 code points mismatched
SWEEP_EXIT=0
```

3,336,192 contexts = every scalar value in three contexts (bare, mid-word, after a space),
skipping surrogates. Zero mismatches.

## Why enumeration and not sampling
Pre-tokenizer class boundaries are exactly where a port drifts (Unicode `L*`/`N*` categories,
`Zs`, combining marks). Sampling hides the tail; enumeration closes it. Same doctrine as the
1:1 parity standard: byte-identical or it is a bug.

## Encoder path (separate stage, same rule)
`tools/ab_encoder_ids.py` — 12 prompts × (C11 vs HF): all `IDENTICAL`, `AB ENCODER IDS: PASS  12 prompts, 3011 ids`.

Note: a gate run that executed while another process held/rewrote `build/wubumm_tok_encode.exe`
reported `12 prompts, 0 ids`. That is a build-window artifact (partially written exe), not a code
regression — the harness passes with the exe free. Do not treat a `0 ids` encoder failure as a
tokenizer bug until `tools/ab_encoder_ids.py` is run standalone.

## Gate wiring
`tools/tok_gate.sh` now runs the apostrophe rule-space matrix (4123 cases) and the encoder AB stage,
so both are enforced on every gate run rather than by hand.
