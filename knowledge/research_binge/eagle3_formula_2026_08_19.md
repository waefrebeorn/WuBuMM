# EAGLE-3 draft-head formula (acquired, referenced) — for the LLM-speedup Lego

> Source: https://github.com/SafeAILab/EAGLE (cloned to reference/EAGLE), paper
> https://arxiv.org/pdf/2503.01840. Extracted by acquire delegate from cnets.py:842-855,
> main.py:284-286. Saved referenced per mandate. 2026-08-19.

## Architecture
- Draft head is appended to the BASE LLM. It is fed a **fusion of low/mid/high-level base-LLM
  features** (not just the top layer, unlike EAGLE-1/2). Trained with **training-time test**:
  the head consumes its OWN predicted features at training time (not teacher-forced ground truth).

## Loss (exact, from cnets.py:842-855 + main.py:284-286)
Per-draft-position cross-entropy / KL to the base LLM's softmax distribution, summed with
exponentially decaying weights:

    ploss_weight = [0.8 ** i]
    ploss = Σ_i  0.8^i · ( -Σ  position_mask · target_p · log_softmax(draft_head_i) )

where `i` is the draft position (0 = next token, 1 = token after that, ...), `target_p` is the
base LLM's softmax at that position, and `draft_head_i` is the i-th draft-head output.

## Implication for WuBuMM
- This is the rigorous, training-based draft head. Our `wubumm_speculate.c` already implements
  the EXACT Leviathan 2023 vanilla speculative-decoding acceptance (distribution-identical,
  no training) using the 0.8B as draft — that is the training-FREE path and is verified.
- EAGLE-3's head would be a SUPERIOR Lego to swap in later (higher draft accuracy → more
  accepted tokens/round) ONCE we have a training loop. Gate it by cosine vs the vanilla-SD
  acceptance rate / output distribution via `wubumm_cosine`.
- For the immediate "replace 8B with 0.8B" goal, OPD+CKA (todo #3) + MTP heads (todo #4) are
  the priority; EAGLE-3 head-training is a later enhancement, not a blocker.
