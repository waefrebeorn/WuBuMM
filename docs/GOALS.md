# GOALS — WuBuMM speed and accuracy

Scoreboard. Baselines are measured (LEDGER ids). Targets are commitments with a gate,
not aspirations. Update the Status column only with a ledger row behind it.

Rule: **a goal is met when the gate passes and a LEDGER row records it.** No row, no credit.

## Baseline right now (re-baselined 2026-11-26 late, L16/L17)

⚠️ **Every speed number recorded before L16 was measured with the debugger on**
(`H3_NO_DEBUG` unset), which inflates block 1 by 80x. The clean numbers:

| metric | clean (`H3_NO_DEBUG=1`) | old (debug on) | src |
|---|---|---|---|
| 2-step wall | **80.6 s** | 126.0 s | L17 / L08 |
| steady-state step | **~23 s** | 48.7 s | L17 derived |
| … compute | **13.7 s** (50 × 273 ms) | 37.3 s | L16 |
| … upload | 6.6 s warm / 11.7 s cold | 5.8 s | L17/L05 |
| process/init (one-time) | **~34 s** | same | L17 vs wall |
| block 1 compute | **296 ms** | 23,663 ms | L16 |
| 1-step latent | `eebe29c5…` | unchanged | L09 (debug only reads) |
| 2-step latent | `4d106bd7…` | unchanged | L17 |
| weight parity (widen) | exact, cos 1.000000000 | — | L04 |
| tensor-core GEMM parity | cos 0.999999987 | — | L10 |
| text conditioning | **unmeasured** (26.7 GB 32B on CPU) | — | — |
| VAE + MP4 | **unmeasured** | — | — |

## SPEED goals

| id | goal | target | gate | status |
|---|---|---|---|---|
| **S1** | Account for the wall | named stages sum within **5%**, no gap > 1 s | 2 steps: 54.5 + 43.4 s vs 132.1 s wall = **0.2%** unexplained | ✅ **closed** (L16) |
| **S2** | Residency | 1st request ≤ **45 s**, later requests ≤ **25 s** (no 34 s init per call) | 2nd request in-process, no re-load, same hash | ❌ open |
| **S3** | Steady step | ≤ **12 s** (from ~23 s clean) | upload ≤ 3 s (sequential pinned read) + compute ≤ 9 s (tensor cores) | ❌ open |
| **S4** | Text conditioning | ≤ **5 s** per prompt (from unknown, likely 30–120 s) | timed, with a measured cos vs native dump | ❌ open |
| **S5** | End-to-end request | ≤ **90 s** for a 2-step clip, then ≤ **45 s** warm | prompt → mp4, wall clock | ❌ open |
| **S6** | Throughput | ≥ **1 request / 2 min** sustained, 3 deep | queue drain, no OOM | ❌ open |

**Honest note on S2/S3:** the original targets (≤60 s/step, ≤30 s steady) are now met — but
**by correcting a broken measurement, not by optimising anything.** That does not count as
engineering progress. The targets above are set against the clean baseline so the next
wins are real wins. S1 is the one goal genuinely closed today.

Order matters: S1 before S2 (you cannot claim a speedup you cannot attribute), S2 before
S3 (residency is a precondition for a stable steady-state number), S4 in parallel with S2
because it is a different stage and the biggest unknown.

## ACCURACY goals

| id | goal | target | gate | status |
|---|---|---|---|---|
| **A1** | No silent divergence | every arithmetic change cos ≥ **0.999** vs F32; every copy/scheduling change **byte-identical** | latent hash + parity probe | ✅ doctrine in force |
| **A2** | PK conditioning is measured, not assumed | cos on **our own** prompt recorded; **≥ 0.90** else stop | `encode_text_pk.py --compare` vs the 76x5120 native dump | ❌ open |
| **A3** | Per-request quality gate | 0 NaN/Inf, audio non-silent, frames non-black, duration correct | automated check before a job is served | ❌ open |
| **A4** | Determinism | same seed → **identical** output hash across 3 runs | 3 runs, sha256 | ✅ 1-step proven (3 runs identical); 2-step ❓ |
| **A5** | Zero regression | reference latents never move without a ledger row explaining why | `gate.sh` on every change | ✅ in force |

A1 is the only one that is already true. Everything else is a claim to earn.

## Definition of done for "the engine is fast and accurate"

1. S1 closed: the step is fully attributed.
2. S2 + S3 closed: a resident process does a step in ≤ 30 s.
3. S4 + A2 closed: conditioning ≤ 5 s with a measured, recorded cosine.
4. S5 + S6 closed: an agent gets a clip in ≤ 90 s, repeatedly, without OOM.
5. A3 closed: unattended runs cannot serve a broken clip.

## What we explicitly will NOT do

- Chasing GB/s on the link (12.60 of a 13.1 ceiling).
- Simplifying arithmetic to make a gate pass (Procrustes instead of Ridge, F16 accumulate
  instead of F32, dropping the widen parity).
- Reporting a speedup with a different workload shape (`150 batches/77 GB` vs `50/38.5` —
  the wall clocks were flat while the link rate quadrupled; only per-unit rates compare).
- Quoting a vendor cosine as our own measurement.
