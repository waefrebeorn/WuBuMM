# D1 SPEED RESEARCH — software-only, recursive (2026-08-24)

Boss directive: real-time or it's wrong. Hardware is not the solution; software is.

## Verified bottleneck (runtime artifact)
- GKD v4: 1 step ≈ 8 min. Step = student on-policy generate(32-64 tok) ×8/step
  + teacher NF4 forward per token position. Generation dominates (~85%).
- Probe artifact: `TRAIN OK in 496.3 s` for bounded 2-step run.

## THE ANSWER: Lightning OPD — offline OPD (arXiv 2604.13010, cited 18)
**Precompute teacher log-probs ONCE over rollouts, reuse forever.**
- 3.6–4.0× speedup measured. Eliminates live teacher during training entirely.
- "Teacher consistency" condition: same teacher must generate data AND supervise.
- Repo: github.com/jet-ai-projects/Lightning-OPD
- Even stronger variant ([2509.26497]): store top-k=10 teacher logits per token
  (full distribution vector) instead of scalar logprob → richer KD signal,
  still offline.
- Standard OPD costs ~4× SFT compute; offline OPD ≈ SFT cost. That's the jump.

## Supporting stack (ranked by expected gain)
1. **Offline teacher caching (Lightning OPD)** — 4×. Phase A: teacher scores the
   whole 21K corpus once (one pass, ~hours); Phase B: train student against
   cached logits with NO teacher in VRAM → student-only training at SFT speed.
   VRAM freed: 5.2GB teacher gone → batch size can go up too.
2. **Top-k logit storage (2509.26497)** — k=10 per position covers >99% mass;
   forward_kl_topk (verl-style) on cached top-k. Storage tiny vs full vocab.
3. **Prune-OPD truncation (2605.07804)** — −37–68% time via drift-aware rollout
   truncation. Applies if we keep any on-policy phase.
4. **MiniPLM difference sampling (2410.17215)** — teacher+reference score corpus
   once; train only on high-diff samples. Data-efficiency multiplier on top of #1.
5. **TOP-D / TIP (LinkedIn OPSD repo)** — zero-extra-compute loss improvements;
   TIP = token-importance weighting (already queued as task `tip.`).

## Recursive plan (each phase feeds the next)
- **Phase A (now)**: kill v4 mid-flight after checkpoint-50 lands OR immediately —
  its role was proving the pipeline; it did. Switch to Lightning-style:
  script `tools/cache_teacher_logprobs.py` — teacher scores music3_gkd.jsonl,
  stores top-k=10 logits/position to disk (RAM-friendly chunks).
- **Phase B**: student-only trainer on cached logits (forward_kl_topk). Expected
  ~30-60s/step instead of 480s → real-time-ish loop. No teacher VRAM.
- **Phase C**: refresh cache periodically with NEW student rollouts (semi-on-policy
  recursion) — keeps on-policy benefit at a fraction of cost. This is the
  recursive improvement loop made literal: each cycle's student generates the
  next cycle's supervision.

## DA check (Claim→Verify→Risk→Mitigate)
- Claim: offline OPD preserves quality. Verify: Lightning paper shows parity
  under teacher-consistency; our gate = cosine ≥0.95 vs 8B hiddens regardless.
- Risk: staleness of cached signal. Mitigate: Phase C refresh cadence.
- Risk: our corpus is structured captions (short) — cache pass is cheap here
  (~21K rows × short prompts), unlike reasoning-length corpora.
