# Building the looped student without pretraining (distillation plan)

The user's correction is right and it changes the plan: the student does not have to be trained from
scratch. The published route is distillation from the teacher we already have, and the pieces are
cheap because the engine owns both ends of the pipeline.

## Why this is affordable, with numbers

Teacher traces (one 448x256 step is 23.4 s on this rig):

| traces | teacher time |
|---|---|
| 200 | 1.3 h |
| 1,000 | 6.5 h |
| 5,000 | 32.5 h |

Student, B=4 unique blocks looped 12 times to reproduce the teacher's 50-layer depth:

| item | size |
|---|---|
| merged base weights, INT8 | 1.50 GB |
| merged base weights, f16 | 3.01 GB |
| per-loop LoRA, all 48 loop positions at rank 16 | 320 MB fp32 |

Base plus adapters fits in a 6.8 GB budget with room to spare, which is the whole point: a model that
today needs 19.5 GB streamed can become a resident model with tensor cores on.

## The route, cheapest first

1. **Merge adjacent blocks by weight averaging** - 50 blocks into 4 - and run it. No training at all.
   This is the trivial experiment the user is describing, and it either lands close or it does not.
   Gate: cos >= 0.999 against the reference latent, plus a perceptual check because a video model can
   produce a matching latent with worse motion.
2. **If merging is close but not there, add per-loop LoRA** (rank 16, one adapter per loop position,
   320 MB total) trained on teacher latents. This is the distillation step proper: the teacher supplies
   the target, the student supplies the loops.
3. **If neither lands, distil a new student** with the teacher as supervisor, which is the expensive
   version and only after 1 and 2 have produced a measured curve to extrapolate from.

## Why the engine makes this cheap instead of research

- The forward path already exists, so the teacher trace generator is a flag, not a project.
- The per-block and per-gate dumps already exist, so the distillation targets are not just final latents
  but intermediate features, which is what makes layer distillation work at all.
- The oracle and the byte-identical harness already exist, so every student iteration is measured the
  same way the engine itself is measured.
- Both teacher and student run in the same harness, so there is no framework skew between the targets
  and the student's own outputs.

## Honest risks

- Merging adjacent blocks is not guaranteed to survive for a video diffusion transformer; the evidence
  is stronger for BERT-family and image diffusion. This is why step 1 runs before step 3.
- The gate is the hard part: cos >= 0.999 on the latent can pass while motion degrades. A perceptual or
  temporal check has to accompany it, or we will ship a fast model that looks wrong in motion.
- Loop count per token or per step may want to be adaptive; that is a later question than whether the
  student matches at all.

## The adapter path already exists in this engine (checked, not assumed)

grep of the source turns up real LoRA plumbing, so per-loop adapters are not a new subsystem:

- `src/h3vk2_blockw.c` has `pi3_adapter` and calls `pi3_apply_lora(lname, bw->out, H, IH, 0)`,
  `pi3_apply_lora(lname, bw->fc1, 2*FD, H, 0)` and `pi3_apply_lora(lname, bw->fc2, H, FD, 0)`,
  i.e. adapters are applied to out_proj, fc1 and fc2 while block weights are prepared.
- `h3vk2_wload_pick(wl, pi3_has(name) ? pi3_adapter : st, name)` selects adapter-aware weights per
  tensor, so an adapter can be present for one matrix and absent for another.
- The rank-0 path derives the adapter's shape rather than assuming it, and a shape that cannot fit is
  fatal instead of a silently skipped adapter.

Consequence for the plan: a per-loop adapter does NOT have to cost anything per dispatch. Fold
W + BA once at load and the runtime sees a plain matrix. One per-loop LoRA at rank 16 is 1.75 M
params (6.7 MB fp32) across qkv, out, fc1 and fc2; 48 loop positions is 320 MB on disk and 48 small
folds at load. So the engine can already execute "one physical block behaving like twelve" without a
new inference path - what it cannot yet do is train the adapters, and that is a separate rig task.
