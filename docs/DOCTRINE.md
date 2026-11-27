# DOCTRINE — how WuBuMM proves things

Project-wide rules. Derived from wubuwizard's engine-standards work plus the H3 port's
own failures. **Where any other doc disagrees with this one, this one wins.**

## 1. One pinned oracle per role

| role | oracle | note |
|---|---|---|
| H3 model semantics | the dense PyTorch/mlx reference the ckpt ships from | pin the commit in `docs/LEDGER.md` |
| Numeric parity | `wubbum_st_get_f32` (CPU) as the dtype-truth reader | never hand-roll a formula to explain a graph |
| Speed truth | the phase split (`H3_TIMING`/`H3_STAGE_TIMING`) with `H3_SYNC_STAGES=1` | unsynced stage timings are fiction |

If two references disagree, that is a finding: measure which reproduces the checkpoint's
own output and record it. Never average, never pick by preference.

## 2. Gates: exact for copies, cos for arithmetic

- Any change that only reorders **copies, layout, staging or dtype conversion** must land
  on a **byte-identical** latent `eebe29c574f980750456e3a07ecf486de1a3e39dd0e40a45b593ce21cf66f4a5`
  (1 step), plus identical printed `Euler: max_abs` and `Velocity: rms`. Two-step golden is
  `4d106bd70db5c2bd56fe6468eb9fb56f09822d4733c37590b2a2252564d553a2`.
- Any change to **actual arithmetic** (tensor cores, different accumulate order, quant)
  cannot be byte-identical. Gate it on **cos >= 0.999** against the F32 path on the
  identical tensors, plus unchanged top-line quality.
- For a dtype conversion or a copy the only acceptable weight-level result is
  `exact == n`, `max_abs == 0.0`, `cos == 1.000000000`. Anything below 1.0 is a bug,
  never "F32 noise".

## 3. Prove at the narrowest point first

Weight-level before output-level; one block before fifty; one kernel before the engine.
`H3_WIDEN_PARITY=1` (block 0, dumps widened weights and diffs against the CPU reader) is
the template: it costs a second and it is the reason a silent garbage-weights bug did not
ship.

## 4. Sanity-check against a physical ceiling

- Link: Gen3 x16 raw 15.75 GB/s; 13.1 GB/s measured is the ceiling. x4 is 3.94 raw.
- FP16 tensor peak on this card is 44.6 TFLOPS (f32 accum) / 89.2 (f16 accum).
  Anything measured above ~90% of spec is a **measurement bug**, not a discovery.
- A call that returns instantly and reports a plausible status is usually a no-op path.
  (`CUBLAS_COMPUTE_16F` reads alpha/beta as half pointers; a float 1.0f reads as 0.0 and
  BLAS skips the multiply entirely while returning SUCCESS.)

## 5. Every quoted number carries provenance

Add a row to `docs/LEDGER.md`: id, value, command/flags, machine state, commit. If it is
not in the ledger, it is an anecdote and will be re-litigated.

## 6. Performance floor alongside correctness

A correct engine that is unusably slow has no user. Every correctness gate gets a
companion floor (e.g. "1 step <= 90 s at x16", "2-step latent matches in <= 130 s") so
"verified" cannot quietly mean "verified and dead".

## 7. Report shape

Claim -> **Verify** (artifact, not reasoning) -> **Risk** -> **Mitigate**. Tag every claim
✅ Verified | 🟡 Partial | ❓ Unchecked | 🔴 Broken | ⚠️ DA Flag. Report failures and
retractions in the same place as wins; a hidden regression costs more than an honest gap.

## 8. Doc hygiene

- **Turn the instrument off before you time anything.** WuBuMM's debug path is ON unless
  `H3_NO_DEBUG=1`, and it runs full buffer downloads plus `.bin` writes *inside block 1 of
  every step*. Measured: block 1 compute **23,663 ms with debug vs 296 ms without — 80x**.
  Every performance baseline taken without `H3_NO_DEBUG=1` is void (this includes all of
  L07/L08 as recorded; superseded numbers are in the ledger). Debug only reads, so latent
  hashes are unaffected and old goldens remain valid.
- Retire stale claims explicitly (see the retraction list in `docs/STATUS.md`); a
  six-month-old "current state" file is a trap, so `docs/STATUS.md` carries a date.
- A phase label is a bookmark, not a definition: unsynced stage attribution charges
  pending GPU work to whichever stage waits next.
- Pattern-searching source as an edit anchor has failed repeatedly in this project and in
  wubuwizard. Use printed line numbers, and `git add` explicit paths when the tree holds
  in-flight work.
