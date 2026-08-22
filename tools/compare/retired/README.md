# RETIRED comparison scripts

These hand-rolled numpy reference scripts were superseded on 2026-08-20 because
they DRIFTED from the real HF model and produced the "schizophrenic" mismatches
that confused LLM verification.

## Diagnosis (2026-08-20)
- The C engine `wubumm_qwen3.c` was triple-checked against REAL
  `transformers.Qwen3ForCausalLM` (forward hooks capturing ln1/attn/postattn/ln2/out):
  **every stage cosines ≈ 1.0000** at L0/L1/L5/L6. The engine is CORRECT.
- `ref_llm_36.py` (36-layer numpy) agrees with the engine at cos 0.9976 (direction),
  BUT its L6 norm (3665) is 4.4× off from the true HF L6 norm (16199.6). It is
  direction-consistent but scale-wrong — keep as a SECONDARY ref only.
- `ref_llm_36_layers.py` and `ref_llm_36_stages.py` were WRONG: their L5/L6 stages
  cosine 0.01–0.55 against the engine. They hand-reimplemented attention/RMSNorm
  with subtly different conventions and were never validated against HF.

## Replacement (authoritative)
Use these instead — they call REAL HF model code, not reimplemented math:
- `tools/compare/ref_hf_anchor.py`  — prints per-layer post-block norms from real HF.
- `tools/compare/ref_hf_stages.py`  — hooks real HF to dump ln1/attn/postattn/ln2/out
                                     matching the engine's `dbg_dump` semantics exactly.
- cosine harness: `tools/compare/cmp_stages_hf.py` (engine dbg_dump vs HF hook dumps).

## Stage-name gotcha (was part of the schizophrenia)
The engine's `dbg_dump("gate")` fires AFTER `ffn_in = silu(gate)*up` is combined,
so it is the POST-combine quantity. Do NOT name a pre-silu `W1@x2` tensor "gate".
The HF stage dumper intentionally does NOT dump "gate" for this reason.
